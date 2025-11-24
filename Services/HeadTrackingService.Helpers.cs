using HeadTracking.Models;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using WindowsPoint = System.Windows.Point;
using WindowsRect = System.Windows.Rect;

namespace HeadTracking.Services;

public sealed partial class HeadTrackingService
{
    private static Rect ExpandFace(Rect face, Size frameSize, double paddingFraction)
    {
        var padX = (int)Math.Round(face.Width * paddingFraction);
        var padY = (int)Math.Round(face.Height * paddingFraction);

        var x = face.X - padX;
        var y = face.Y - padY;
        var width = face.Width + padX * 2;
        var height = face.Height + padY * 2;

        return ClampToFrame(new Rect(x, y, width, height), frameSize);
    }

    private static Rect ClampToFrame(Rect rect, Size frameSize)
    {
        var x = Math.Max(0, rect.X);
        var y = Math.Max(0, rect.Y);
        var width = Math.Max(1, Math.Min(rect.Width, frameSize.Width - x));
        var height = Math.Max(1, Math.Min(rect.Height, frameSize.Height - y));

        return new Rect(x, y, width, height);
    }

    private static Rect BuildOverlayFaceFromLandmarks(Rect detectionFace, IReadOnlyList<WindowsPoint> normalizedLandmarks, Size frameSize)
    {
        if (normalizedLandmarks.Count == 0)
        {
            return BuildOverlayFace(detectionFace, frameSize);
        }

        var minX = normalizedLandmarks.Min(p => p.X);
        var minY = normalizedLandmarks.Min(p => p.Y);
        var maxX = normalizedLandmarks.Max(p => p.X);
        var maxY = normalizedLandmarks.Max(p => p.Y);

        var width = Math.Max(1, (int)Math.Round((maxX - minX) * detectionFace.Width));
        var height = Math.Max(1, (int)Math.Round((maxY - minY) * detectionFace.Height));
        if (width == 0 || height == 0)
        {
            return BuildOverlayFace(detectionFace, frameSize);
        }

        var x = detectionFace.X + (int)Math.Round(minX * detectionFace.Width);
        var y = detectionFace.Y + (int)Math.Round(minY * detectionFace.Height);
        var rect = ClampToFrame(new Rect(x, y, width, height), frameSize);

        return BuildOverlayFace(rect, frameSize);
    }

    private double EstimateNormalizedForeheadY(IReadOnlyList<WindowsPoint> normalizedLandmarks)
    {
        if (normalizedLandmarks.Count == 0)
        {
            return 0.5;
        }

        var sampleCount = Math.Max(1, normalizedLandmarks.Count / 3);
        var buffer = _foreheadYBuffer;
        buffer.Clear();
        if (buffer.Capacity < sampleCount)
        {
            buffer.Capacity = sampleCount;
        }

        for (var i = 0; i < normalizedLandmarks.Count; i++)
        {
            var y = Math.Clamp(normalizedLandmarks[i].Y, 0d, 1d);
            if (buffer.Count < sampleCount)
            {
                buffer.Add(y);
                continue;
            }

            var maxIndex = 0;
            var maxValue = buffer[0];
            for (var j = 1; j < buffer.Count; j++)
            {
                var value = buffer[j];
                if (value > maxValue)
                {
                    maxValue = value;
                    maxIndex = j;
                }
            }

            if (y < maxValue)
            {
                buffer[maxIndex] = y;
            }
        }

        if (buffer.Count == 0)
        {
            return 0.5;
        }

        var sum = 0d;
        for (var i = 0; i < buffer.Count; i++)
        {
            sum += buffer[i];
        }

        return Math.Clamp(sum / buffer.Count, 0d, 1d);
    }

    private (double RelativeX, double RelativeY) ComputeRelativePosition(Rect detectionFace, Size frameSize, IReadOnlyList<WindowsPoint> normalizedLandmarks)
    {
        if (normalizedLandmarks.Count == 0)
        {
            return (FaceCenterRelativeX(detectionFace, frameSize), ComputeForeheadRelativeY(detectionFace, frameSize));
        }

        var meanX = RobustAverage(normalizedLandmarks.Select(p => p.X));
        var foreheadY = EstimateNormalizedForeheadY(normalizedLandmarks);

        var relativeX = Math.Clamp((detectionFace.X + meanX * detectionFace.Width) / frameSize.Width, 0d, 1d);
        var relativeY = Math.Clamp((detectionFace.Y + foreheadY * detectionFace.Height) / frameSize.Height, 0d, 1d);

        return (relativeX, relativeY);
    }

    private HeadTrackingResult FailAndReset()
    {
        _lastFace = null;
        _missedDetections = 0;
        _trackingTemplate?.Dispose();
        _trackingTemplate = null;
        ResetPendingDetection();
        ResetTemplateMatchState();
        return HeadTrackingResult.Failed();
    }

    private static WindowsPoint ClampUnitPoint(WindowsPoint point) =>
        new(Math.Clamp(point.X, 0d, 1d), Math.Clamp(point.Y, 0d, 1d));

    private static WindowsRect ClampNormalizedRect(WindowsRect rect) =>
        new(
            Math.Clamp(rect.X, 0d, 1d),
            Math.Clamp(rect.Y, 0d, 1d),
            Math.Clamp(rect.Width, 0d, 1d),
            Math.Clamp(rect.Height, 0d, 1d));

    private static Rect BuildOverlayFace(Rect baseFace, Size frameSize) =>
        ClampToFrame(ExpandFace(baseFace, frameSize, OverlayPaddingFraction), frameSize);

    private static WindowsRect ToNormalizedRect(Rect face, Size frameSize)
    {
        var width = Math.Max(1d, frameSize.Width);
        var height = Math.Max(1d, frameSize.Height);

        var x = Math.Clamp(face.X / width, 0d, 1d);
        var y = Math.Clamp(face.Y / height, 0d, 1d);
        var rectWidth = Math.Clamp(face.Width / width, 0d, 1d);
        var rectHeight = Math.Clamp(face.Height / height, 0d, 1d);

        return new WindowsRect(x, y, rectWidth, rectHeight);
    }

    private void FillTensor(Mat image, DenseTensor<float> tensor, int channelStride)
    {
        if (!image.IsContinuous())
        {
            using var contiguous = image.Clone();
            FillTensor(contiguous, tensor, channelStride);
            return;
        }

        var width = image.Cols;
        var height = image.Rows;
        var buffer = tensor.Buffer.Span;
        var indexer = image.GetGenericIndexer<Vec3f>();

        for (var y = 0; y < height; y++)
        {
            var rowOffset = y * width;
            for (var x = 0; x < width; x++)
            {
                var pixel = indexer[y, x];
                var baseIndex = rowOffset + x;
                buffer[baseIndex] = pixel.Item0;
                buffer[baseIndex + channelStride] = pixel.Item1;
                buffer[baseIndex + channelStride * 2] = pixel.Item2;
            }
        }
    }

    private static List<WindowsPoint> ExtractCoordinates(Tensor<float> output, IReadOnlyList<int> shape)
    {
        var coords = new List<WindowsPoint>();
        var outputLength = (int)output.Length;
        if (outputLength == 0)
        {
            return coords;
        }

        if (shape.Count >= 3 && shape[^1] == 2)
        {
            var landmarkCount = shape[^2];
            if (landmarkCount <= 0)
            {
                landmarkCount = outputLength / 2;
            }

            for (var i = 0; i < landmarkCount; i++)
            {
                var offset = i * 2;
                if (offset + 1 >= outputLength)
                {
                    break;
                }

                coords.Add(new WindowsPoint(output[offset], output[offset + 1]));
            }

            return coords;
        }

        var pairs = outputLength / 2;
        for (var i = 0; i < pairs; i++)
        {
            var offset = i * 2;
            coords.Add(new WindowsPoint(output[offset], output[offset + 1]));
        }

        return coords;
    }

    private List<WindowsPoint> NormalizeLandmarks(IReadOnlyList<WindowsPoint> coordinates)
    {
        var buffer = _landmarkFilterBuffer;
        buffer.Clear();
        if (buffer.Capacity < coordinates.Count)
        {
            buffer.Capacity = coordinates.Count;
        }

        var minVal = double.PositiveInfinity;
        var maxAbs = 0d;

        foreach (var point in coordinates)
        {
            if (double.IsNaN(point.X) ||
                double.IsNaN(point.Y) ||
                double.IsInfinity(point.X) ||
                double.IsInfinity(point.Y))
            {
                continue;
            }

            buffer.Add(point);
            var candidateMin = Math.Min(point.X, point.Y);
            minVal = Math.Min(minVal, candidateMin);
            maxAbs = Math.Max(maxAbs, Math.Max(Math.Abs(point.X), Math.Abs(point.Y)));
        }

        if (buffer.Count == 0)
        {
            return buffer;
        }

        var needsShift = minVal < 0d;
        var useInputDims = maxAbs > 1.5;
        var safeWidth = Math.Max(1, _inputWidth);
        var safeHeight = Math.Max(1, _inputHeight);

        for (var i = 0; i < buffer.Count; i++)
        {
            var point = buffer[i];
            var x = point.X;
            var y = point.Y;

            if (useInputDims)
            {
                x /= safeWidth;
                y /= safeHeight;
            }
            else if (needsShift)
            {
                x = (x + 1d) * 0.5;
                y = (y + 1d) * 0.5;
            }

            buffer[i] = ClampUnitPoint(new WindowsPoint(x, y));
        }

        return buffer;
    }

    private static double RobustAverage(IEnumerable<double> values)
    {
        var ordered = values.OrderBy(v => v).ToArray();
        if (ordered.Length == 0)
        {
            return 0d;
        }

        if (ordered.Length <= 4)
        {
            return ordered.Average();
        }

        var trim = Math.Max(1, ordered.Length / 10);
        return ordered.Skip(trim).Take(ordered.Length - trim * 2).Average();
    }

    private static int GetDimension(IReadOnlyList<int> dimensions, int index, int fallback)
    {
        if (dimensions.Count <= index)
        {
            return fallback;
        }

        var value = dimensions[index];
        return value > 0 ? value : fallback;
    }

    private static double ComputeForeheadRelativeY(Rect face, Size frameSize)
    {
        var safeHeight = Math.Max(1d, frameSize.Height);
        return Math.Clamp((face.Y + face.Height * ForeheadOffsetFraction) / safeHeight, 0d, 1d);
    }

    private static double FaceCenterRelativeX(Rect face, Size frameSize)
    {
        var safeWidth = Math.Max(1d, frameSize.Width);
        return Math.Clamp((face.X + face.Width / 2d) / safeWidth, 0d, 1d);
    }

    private static Mat RentMat(ref Mat? buffer, int width, int height, MatType type)
    {
        width = Math.Max(1, width);
        height = Math.Max(1, height);

        if (buffer is null || buffer.Width != width || buffer.Height != height || buffer.Type() != type)
        {
            buffer?.Dispose();
            buffer = new Mat(height, width, type);
        }

        return buffer;
    }
}
