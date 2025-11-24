using HeadTracking.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using WindowsPoint = System.Windows.Point;
using WindowsRect = System.Windows.Rect;

namespace HeadTracking.Services;

public sealed partial class HeadTrackingService : IDisposable
{
    private const int MaxMissedDetections = 2;
    private const double DetectionPaddingFraction = 0.22;
    private const double OverlayPaddingFraction = 0.34;
    private const double ForeheadOffsetFraction = 0.2;
    private const int MaxTemplateDimension = 200;

    private readonly InferenceSession _session;
    private readonly InferenceSession _faceDetectionSession;
    private const string LandmarkOutputName = "lmks";
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly IReadOnlyList<int> _outputDimensions;
    private readonly int _inputWidth;
    private readonly int _inputHeight;
    private readonly DenseTensor<float> _inputTensor;
    private readonly int _channelStride;
    private readonly string _faceDetectionInputName;
    private readonly string _faceDetectionRegressorsName;
    private readonly string _faceDetectionClassifiersName;
    private readonly DenseTensor<float> _faceDetectionInputTensor;
    private readonly int _faceDetectionChannelStride;
    private readonly Anchor[] _faceDetectionAnchors;
    private readonly object _trackLock = new();
    private Mat? _grayFrame;
    private Mat? _resizedFace;
    private Mat? _rgbFace;
    private Mat? _floatFace;
    private Mat? _detectionRgb;
    private Mat? _detectionResized;
    private Mat? _detectionFloat;
    private Mat? _trackingTemplate;
    private Mat? _templateMatchResult;
    private Rect? _pendingDetection;
    private int _pendingDetectionStreak;
    private Rect? _lastFace;
    private Rect? _lastTemplateMatch;
    private int _templateMatchStreak;
    private int _missedDetections;
    private readonly List<WindowsPoint> _landmarkFilterBuffer = [];
    private readonly List<double> _foreheadYBuffer = [];
    private bool _disposed;

    public HeadTrackingService(string landmarkModelPath, string faceDetectionModelPath)
    {
        if (!File.Exists(landmarkModelPath))
        {
            throw new FileNotFoundException("Face landmark model not found.", landmarkModelPath);
        }

        if (!File.Exists(faceDetectionModelPath))
        {
            throw new FileNotFoundException("Face detection model not found.", faceDetectionModelPath);
        }

        using var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_PARALLEL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount),
            InterOpNumThreads = Math.Max(1, Environment.ProcessorCount)
        };

        _session = new InferenceSession(landmarkModelPath, options);
        _faceDetectionSession = new InferenceSession(faceDetectionModelPath, options);

        _inputName = _session.InputMetadata.Keys.First();
        if (!_session.OutputMetadata.ContainsKey(LandmarkOutputName))
        {
            throw new InvalidOperationException($"Expected landmark output \"{LandmarkOutputName}\" not found.");
        }

        _outputName = LandmarkOutputName;
        _outputDimensions = _session.OutputMetadata[_outputName].Dimensions;

        var inputMeta = _session.InputMetadata[_inputName];
        _inputHeight = GetDimension(inputMeta.Dimensions, 2, 192);
        _inputWidth = GetDimension(inputMeta.Dimensions, 3, 192);
        _inputTensor = new DenseTensor<float>([1, 3, _inputHeight, _inputWidth]);
        _channelStride = _inputHeight * _inputWidth;

        _faceDetectionInputName = _faceDetectionSession.InputMetadata.Keys.First();
        _faceDetectionRegressorsName = _faceDetectionSession.OutputMetadata.Keys.First(k => k.Contains("regressors"));
        _faceDetectionClassifiersName = _faceDetectionSession.OutputMetadata.Keys.First(k => k.Contains("classificators"));
        _faceDetectionInputTensor = new DenseTensor<float>([1, 3, FaceDetectionInputSize, FaceDetectionInputSize]);
        _faceDetectionChannelStride = FaceDetectionInputSize * FaceDetectionInputSize;
        _faceDetectionAnchors = GenerateFaceDetectionAnchors();

        if (_faceDetectionAnchors.Length != FaceDetectionNumBoxes)
        {
            throw new InvalidOperationException($"Expected {FaceDetectionNumBoxes} face detection anchors.");
        }
    }

    public HeadTrackingResult Track(Mat frame, CancellationToken token)
    {
        lock (_trackLock)
        {
            if (frame.Width == 0 || frame.Height == 0)
            {
                return FailAndReset();
            }

            var frameSize = new Size(frame.Width, frame.Height);
            Rect? detectionRect = null;
            Rect? fallbackFace = null;

            try
            {
                token.ThrowIfCancellationRequested();

                Mat? gray = null;
                if (_trackingTemplate is not null &&
                    !_trackingTemplate.Empty() &&
                    _lastFace is not null)
                {
                    gray = RentMat(ref _grayFrame, frame.Width, frame.Height, MatType.CV_8UC1);
                    Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
                    Cv2.EqualizeHist(gray, gray);
                }

                detectionRect = DetectFace(frame, gray, frameSize);
                if (detectionRect is null)
                {
                    return FailAndReset();
                }

                _lastFace = detectionRect.Value;

                var detectionFace = ClampToFrame(ExpandFace(detectionRect.Value, frameSize, DetectionPaddingFraction), frameSize);
                fallbackFace = detectionFace;

                using var faceRoi = new Mat(frame, detectionFace);

                var resized = RentMat(ref _resizedFace, _inputWidth, _inputHeight, MatType.CV_8UC3);
                Cv2.Resize(faceRoi, resized, new Size(_inputWidth, _inputHeight), 0, 0, InterpolationFlags.Linear);

                var rgb = RentMat(ref _rgbFace, _inputWidth, _inputHeight, MatType.CV_8UC3);
                Cv2.CvtColor(resized, rgb, ColorConversionCodes.BGR2RGB);

                var floatRgb = RentMat(ref _floatFace, _inputWidth, _inputHeight, MatType.CV_32FC3);
                rgb.ConvertTo(floatRgb, MatType.CV_32FC3, 1.0 / 255.0);

                FillTensor(floatRgb, _inputTensor, _channelStride);

                var input = NamedOnnxValue.CreateFromTensor(_inputName, _inputTensor);
                using var results = _session.Run([input]);
                var outputValue = results.First(r => r.Name == _outputName);
                var outputTensor = outputValue.AsTensor<float>();
                var coordinates = ExtractCoordinates(outputTensor, _outputDimensions);

                if (coordinates.Count == 0)
                {
                    return ForeheadFallback(fallbackFace.Value, frameSize);
                }

                var normalizedLandmarks = NormalizeLandmarks(coordinates);
                var overlayFace = BuildOverlayFaceFromLandmarks(detectionFace, normalizedLandmarks, frameSize);

                var (relativeX, relativeY) = ComputeRelativePosition(detectionFace, frameSize, normalizedLandmarks);

                var normalizedFace = ToNormalizedRect(overlayFace, frameSize);
                return TrackFromNormalized(relativeX, relativeY, normalizedFace);
            }
            catch (Exception ex)
            {
                if (ex is OperationCanceledException)
                {
                    throw;
                }

                Trace.TraceWarning("Head tracking inference failed, falling back to forehead detection: {0}", ex);
                if (fallbackFace is null)
                {
                    return FailAndReset();
                }

                return ForeheadFallback(fallbackFace.Value, frameSize);
            }
        }
    }

    private HeadTrackingResult ForeheadFallback(Rect overlayFace, Size frameSize)
    {
        var normalizedFace = ToNormalizedRect(overlayFace, frameSize);
        var relativeX = FaceCenterRelativeX(overlayFace, frameSize);
        var relativeY = ComputeForeheadRelativeY(overlayFace, frameSize);

        return TrackFromNormalized(relativeX, relativeY, normalizedFace);
    }

    private HeadTrackingResult TrackFromNormalized(double relativeX, double relativeY, WindowsRect? normalizedFace)
    {
        var clampedPoint = ClampUnitPoint(new WindowsPoint(relativeX, relativeY));
        WindowsRect? clampedFace = normalizedFace is null ? null : ClampNormalizedRect(normalizedFace.Value);

        var result = new HeadTrackingResult(true, clampedPoint, clampedFace);
        return result;
    }

    public void Dispose()
    {
        lock (_trackLock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _session.Dispose();
            _faceDetectionSession.Dispose();
            _grayFrame?.Dispose();
            _resizedFace?.Dispose();
            _rgbFace?.Dispose();
            _floatFace?.Dispose();
            _detectionRgb?.Dispose();
            _detectionResized?.Dispose();
            _detectionFloat?.Dispose();
            _trackingTemplate?.Dispose();
            _templateMatchResult?.Dispose();
        }
    }
}
