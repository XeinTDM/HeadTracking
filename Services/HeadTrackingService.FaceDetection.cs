using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Numerics.Tensors;

namespace HeadTracking.Services;

public sealed partial class HeadTrackingService
{
    private const int FaceDetectionInputSize = 128;
    private const int FaceDetectionNumBoxes = 896;
    private const int FaceDetectionNumCoords = 16;
    private const float FaceDetectionMinScore = 0.5f;
    private const float FaceDetectionXScale = 128f;
    private const float FaceDetectionYScale = 128f;
    private const float FaceDetectionWScale = 128f;
    private const float FaceDetectionHScale = 128f;
    private const float FaceDetectionScoreClippingThreshold = 100f;
    private const bool FaceDetectionSigmoidScore = true;
    private const bool FaceDetectionReverseOutputOrder = true;
    private static readonly bool FaceDetectionApplyExponentialOnBoxSize = false;
    private const double FaceDetectionMinScale = 0.1484375;
    private const double FaceDetectionMaxScale = 0.75;
    private const double FaceDetectionAnchorOffsetX = 0.5;
    private const double FaceDetectionAnchorOffsetY = 0.5;
    private const double FaceDetectionInterpolatedScaleAspectRatio = 1.0;
    private const bool FaceDetectionReduceBoxesInLowestLayer = false;
    private const bool FaceDetectionFixedAnchorSize = true;
    private static readonly double[] FaceDetectionStrides = [8, 16, 16, 16];
    private static readonly double[] FaceDetectionAspectRatios = [1.0];
    private const double DetectionRegionPaddingFraction = 0.55;

    private readonly record struct Anchor(double XCenter, double YCenter, double Width, double Height);

    private readonly record struct DetectionCandidate(Rect FaceRect, float Score);

    private Rect? DetectFace(Mat frame, Mat? gray, Size frameSize)
    {
        if (TryTemplateMatch(gray, frameSize) is Rect templateMatch && TryTrackCandidate(templateMatch, frame, gray, frameSize))
        {
            return templateMatch;
        }

        var searchRegion = BuildDetectionRegion(frameSize);
                if (searchRegion is not null &&
            DetectWithMediaPipe(frame, frameSize, searchRegion) is Rect regionDetection &&
            TryTrackCandidate(regionDetection, frame, gray, frameSize))
                {
                    return regionDetection;
                }

        if (DetectWithMediaPipe(frame, frameSize) is Rect detection && TryTrackCandidate(detection, frame, gray, frameSize))
        {
            return detection;
        }

        if (_lastFace.HasValue && _missedDetections < MaxMissedDetections)
        {
            _missedDetections++;
            return _lastFace.Value;
        }

        return null;
    }

    private Rect? DetectWithMediaPipe(Mat frame, Size frameSize, Rect? searchRegion = null)
    {
        if (searchRegion is { Width: > 0, Height: > 0 })
        {
            using var searchArea = new Mat(frame, searchRegion.Value);
            if (RunMediaPipeDetection(searchArea, new Size(searchArea.Width, searchArea.Height), frameSize, applyContinuityBoost: false) is not Rect detected)
            {
                return null;
            }

            var offset = new Rect(
                detected.X + searchRegion.Value.X,
                detected.Y + searchRegion.Value.Y,
                detected.Width,
                detected.Height);

            return ClampToFrame(offset, frameSize);
        }

        return RunMediaPipeDetection(frame, frameSize, frameSize, applyContinuityBoost: true);
    }

    private Rect? RunMediaPipeDetection(Mat frame, Size detectionSize, Size globalFrameSize, bool applyContinuityBoost)
    {
        if (detectionSize.Width <= 0 || detectionSize.Height <= 0)
        {
            return null;
        }

        var rgb = RentMat(ref _detectionRgb, detectionSize.Width, detectionSize.Height, MatType.CV_8UC3);
        Cv2.CvtColor(frame, rgb, ColorConversionCodes.BGR2RGB);

        var resized = RentMat(ref _detectionResized, FaceDetectionInputSize, FaceDetectionInputSize, MatType.CV_8UC3);
        Cv2.Resize(rgb, resized, new Size(FaceDetectionInputSize, FaceDetectionInputSize), 0, 0, InterpolationFlags.Area);

        var normalized = RentMat(ref _detectionFloat, FaceDetectionInputSize, FaceDetectionInputSize, MatType.CV_32FC3);
        resized.ConvertTo(normalized, MatType.CV_32FC3, 1.0 / 127.5, -1.0);

        FillTensor(normalized, _faceDetectionInputTensor, _faceDetectionChannelStride);

        var input = NamedOnnxValue.CreateFromTensor(_faceDetectionInputName, _faceDetectionInputTensor);
        using var results = _faceDetectionSession.Run([input]);
        var regressors = (DenseTensor<float>)results.First(r => r.Name == _faceDetectionRegressorsName).AsTensor<float>();
        var classifiers = (DenseTensor<float>)results.First(r => r.Name == _faceDetectionClassifiersName).AsTensor<float>();

        return DecodeFaceDetections(regressors, classifiers, detectionSize, globalFrameSize, applyContinuityBoost);
    }

    private Rect? DecodeFaceDetections(DenseTensor<float> regressors, DenseTensor<float> classifiers, Size detectionSize, Size globalFrameSize, bool applyContinuityBoost)
    {
        var rawBoxes = regressors.Buffer.Span;
        var rawScores = classifiers.Buffer.Span;
        var bestDetection = (FaceRect: (Rect?)null, Score: double.NegativeInfinity);
        var continuityFace = applyContinuityBoost ? _lastFace : null;
        var continuityFrameSize = applyContinuityBoost ? globalFrameSize : detectionSize;

        for (var i = 0; i < FaceDetectionNumBoxes; i++)
        {
            var score = rawScores[i];
            if (FaceDetectionScoreClippingThreshold > 0)
            {
                score = Math.Clamp(score, -FaceDetectionScoreClippingThreshold, FaceDetectionScoreClippingThreshold);
            }

            if (FaceDetectionSigmoidScore)
            {
                score = Sigmoid(score);
            }

            if (score < FaceDetectionMinScore)
            {
                continue;
            }

            var offset = i * FaceDetectionNumCoords;
            var anchor = _faceDetectionAnchors[i];
            double xCenter = rawBoxes[offset];
            double yCenter = rawBoxes[offset + 1];
            double height = rawBoxes[offset + 2];
            double width = rawBoxes[offset + 3];
            if (FaceDetectionReverseOutputOrder)
            {
                xCenter = rawBoxes[offset];
                yCenter = rawBoxes[offset + 1];
                width = rawBoxes[offset + 2];
                height = rawBoxes[offset + 3];
            }

            xCenter = xCenter / FaceDetectionXScale * anchor.Width + anchor.XCenter;
            yCenter = yCenter / FaceDetectionYScale * anchor.Height + anchor.YCenter;

            if (FaceDetectionApplyExponentialOnBoxSize)
            {
                height = Math.Exp(height / FaceDetectionHScale) * anchor.Height;
                width = Math.Exp(width / FaceDetectionWScale) * anchor.Width;
            }
            else
            {
                height = height / FaceDetectionHScale * anchor.Height;
                width = width / FaceDetectionWScale * anchor.Width;
            }

            var ymin = yCenter - height / 2;
            var xmin = xCenter - width / 2;
            var ymax = yCenter + height / 2;
            var xmax = xCenter + width / 2;

            var normalizedXMin = Math.Clamp(xmin, 0d, 1d);
            var normalizedYMin = Math.Clamp(ymin, 0d, 1d);
            var normalizedXMax = Math.Clamp(xmax, 0d, 1d);
            var normalizedYMax = Math.Clamp(ymax, 0d, 1d);

            if (normalizedXMax <= normalizedXMin || normalizedYMax <= normalizedYMin)
            {
                continue;
            }

            var rect = ClampToFrame(
            new Rect(
                (int)Math.Round(normalizedXMin * detectionSize.Width),
                (int)Math.Round(normalizedYMin * detectionSize.Height),
                Math.Max(1, (int)Math.Round((normalizedXMax - normalizedXMin) * detectionSize.Width)),
                Math.Max(1, (int)Math.Round((normalizedYMax - normalizedYMin) * detectionSize.Height))
            ),
            detectionSize);

            var candidate = new DetectionCandidate(rect, score);
            var candidateScore = ScoreCandidate(candidate, continuityFace, continuityFrameSize);
            if (candidateScore > bestDetection.Score)
            {
                bestDetection = (candidate.FaceRect, candidateScore);
            }
        }

        return bestDetection.FaceRect;
    }

    private Rect? BuildDetectionRegion(Size frameSize)
    {
        if (_lastFace is null)
        {
            return null;
        }

        var region = ClampToFrame(ExpandFace(_lastFace.Value, frameSize, DetectionRegionPaddingFraction), frameSize);
        if (region.Width >= frameSize.Width || region.Height >= frameSize.Height)
        {
            return null;
        }

        return region;
    }

    private static double ScoreCandidate(DetectionCandidate candidate, Rect? lastFace, Size frameSize)
    {
        var score = candidate.Score;
        if (lastFace is null)
        {
            return score;
        }

        var continuityBoost = ComputeIoU(candidate.FaceRect, lastFace.Value) * 0.4;
        var centerDistance = ComputeNormalizedCenterDistance(candidate.FaceRect, lastFace.Value, frameSize);
        var continuityPenalty = Math.Clamp(centerDistance, 0d, 1d) * 0.2;
        return score + continuityBoost - continuityPenalty;
    }

    private static double ComputeIoU(Rect a, Rect b)
    {
        var intersectionX = Math.Max(a.X, b.X);
        var intersectionY = Math.Max(a.Y, b.Y);
        var intersectionX2 = Math.Min(a.X + a.Width, b.X + b.Width);
        var intersectionY2 = Math.Min(a.Y + a.Height, b.Y + b.Height);

        var intersectionWidth = Math.Max(0, intersectionX2 - intersectionX);
        var intersectionHeight = Math.Max(0, intersectionY2 - intersectionY);
        var intersectionArea = intersectionWidth * intersectionHeight;
        var unionArea = (double)a.Width * a.Height + b.Width * b.Height - intersectionArea;

        return unionArea <= 0 ? 0 : intersectionArea / unionArea;
    }

    private static float Sigmoid(float value) => 1f / (1f + MathF.Exp(-value));

    private static Anchor[] GenerateFaceDetectionAnchors()
    {
        var anchors = new List<Anchor>();
        var numStrides = FaceDetectionStrides.Length;
        var layerId = 0;

        while (layerId < numStrides)
        {
            var stride = FaceDetectionStrides[layerId];
            var lastSameStrideLayer = layerId;
            var aspectRatios = new List<double>();
            var scales = new List<double>();

            while (lastSameStrideLayer < numStrides && FaceDetectionStrides[lastSameStrideLayer] == stride)
            {
                var scale = CalculateScale(FaceDetectionMinScale, FaceDetectionMaxScale,
                    lastSameStrideLayer, numStrides);

                if (lastSameStrideLayer == 0 && FaceDetectionReduceBoxesInLowestLayer)
                {
                    aspectRatios.Add(1.0);
                    aspectRatios.Add(2.0);
                    aspectRatios.Add(0.5);
                    scales.Add(0.1);
                    scales.Add(scale);
                    scales.Add(scale);
                }
                else
                {
                    foreach (var aspectRatio in FaceDetectionAspectRatios)
                    {
                        aspectRatios.Add(aspectRatio);
                        scales.Add(scale);
                    }

                    if (FaceDetectionInterpolatedScaleAspectRatio > 0)
                    {
                        var scaleNext = lastSameStrideLayer == numStrides - 1
                            ? 1.0
                            : CalculateScale(FaceDetectionMinScale, FaceDetectionMaxScale,
                                lastSameStrideLayer + 1, numStrides);
                        aspectRatios.Add(FaceDetectionInterpolatedScaleAspectRatio);
                        scales.Add(Math.Sqrt(scale * scaleNext));
                    }
                }

                lastSameStrideLayer++;
            }

            var anchorHeights = new double[scales.Count];
            var anchorWidths = new double[scales.Count];
            for (var i = 0; i < scales.Count; i++)
            {
                var ratioSqrt = Math.Sqrt(aspectRatios[i]);
                anchorHeights[i] = scales[i] / ratioSqrt;
                anchorWidths[i] = scales[i] * ratioSqrt;
            }

            var featureMapHeight = (int)Math.Ceiling(FaceDetectionInputSize / stride);
            var featureMapWidth = (int)Math.Ceiling(FaceDetectionInputSize / stride);

            for (var y = 0; y < featureMapHeight; y++)
            {
                for (var x = 0; x < featureMapWidth; x++)
                {
                    var yCenter = (y + FaceDetectionAnchorOffsetY) / featureMapHeight;
                    var xCenter = (x + FaceDetectionAnchorOffsetX) / featureMapWidth;

                    for (var anchorIndex = 0; anchorIndex < anchorHeights.Length; anchorIndex++)
                    {
                        var width = FaceDetectionFixedAnchorSize ? 1.0 : anchorWidths[anchorIndex];
                        var height = FaceDetectionFixedAnchorSize ? 1.0 : anchorHeights[anchorIndex];
                        anchors.Add(new Anchor(xCenter, yCenter, width, height));
                    }
                }
            }

            layerId = lastSameStrideLayer;
        }

        return [.. anchors];
    }

    private static double CalculateScale(double minScale, double maxScale, int index, int totalStrides)
    {
        if (totalStrides <= 1)
        {
            return (minScale + maxScale) * 0.5;
        }

        return minScale + (maxScale - minScale) * index / (double)(totalStrides - 1);
    }
}
