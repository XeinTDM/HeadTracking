using OpenCvSharp;

namespace HeadTracking.Services;

public sealed partial class HeadTrackingService
{
    private const double DetectionContinuityIoUThreshold = 0.3;
    private const double DetectionContinuityCenterDistanceThreshold = 0.25;
    private const double DetectionPendingIoUThreshold = 0.7;
    private const int DetectionContinuityStreakThreshold = 2;
    private const double TemplateMatchRegionIoUThreshold = 0.65;
    private const int TemplateMatchStreakThreshold = 2;

    private const double TemplateMatchThresholdBase = 0.72;
    private const double TemplateMatchThresholdMin = 0.55;
    private const double TemplateMatchThresholdDecayPerMiss = 0.05;
    private const double TemplateSearchExpandBase = 0.7;
    private const double TemplateSearchExpandMax = 1.6;
    private const double TemplateSearchExpandPerMiss = 0.15;
    private const double TemplateSearchExpandPerSize = 0.35;

    private Rect? TryTemplateMatch(Mat? gray, Size frameSize)
    {
        if (_trackingTemplate is null || _trackingTemplate.Empty() || _lastFace is null || gray is null)
        {
            ResetTemplateMatchState();
            return null;
        }

        var face = _lastFace.Value;
        var expand = GetTemplateSearchExpand(face, frameSize);
        var searchArea = ClampToFrame(ExpandFace(face, frameSize, expand), frameSize);

        if (searchArea.Width < _trackingTemplate.Width || searchArea.Height < _trackingTemplate.Height)
        {
            ResetTemplateMatchState();
            return null;
        }

        using var region = new Mat(gray, searchArea);
        var resultWidth = Math.Max(1, region.Width - _trackingTemplate.Width + 1);
        var resultHeight = Math.Max(1, region.Height - _trackingTemplate.Height + 1);
        var result = RentMat(ref _templateMatchResult, resultWidth, resultHeight, MatType.CV_32FC1);
        Cv2.MatchTemplate(region, _trackingTemplate, result, TemplateMatchModes.CCoeffNormed);
        Cv2.MinMaxLoc(result, out _, out var maxVal, out _, out var maxLoc);

        if (maxVal < GetTemplateMatchThreshold())
        {
            ResetTemplateMatchState();
            return null;
        }

        var matched = ClampToFrame(new Rect(searchArea.X + maxLoc.X, searchArea.Y + maxLoc.Y, _trackingTemplate.Width, _trackingTemplate.Height), frameSize);

        if (!IsCandidateCloseToLastFace(matched, face, frameSize))
        {
            ResetTemplateMatchState();
            return null;
        }

        if (_lastTemplateMatch is null || ComputeIoU(matched, _lastTemplateMatch.Value) < TemplateMatchRegionIoUThreshold)
        {
            _lastTemplateMatch = matched;
            _templateMatchStreak = 1;
            return null;
        }

        _templateMatchStreak++;
        _lastTemplateMatch = matched;

        if (_templateMatchStreak < TemplateMatchStreakThreshold)
        {
            return null;
        }

        ResetTemplateMatchState();
        return matched;
    }

    private double GetTemplateMatchThreshold()
    {
        var threshold = TemplateMatchThresholdBase - _missedDetections * TemplateMatchThresholdDecayPerMiss;
        return Math.Max(TemplateMatchThresholdMin, threshold);
    }

    private double GetTemplateSearchExpand(Rect face, Size frameSize)
    {
        var sizePerimeter = frameSize.Width + frameSize.Height;
        var sizeFactor = sizePerimeter <= 0 ? 0 : Math.Clamp((face.Width + face.Height) / sizePerimeter, 0d, 1d);
        var expand = TemplateSearchExpandBase + _missedDetections * TemplateSearchExpandPerMiss + sizeFactor * TemplateSearchExpandPerSize;
        return Math.Min(TemplateSearchExpandMax, expand);
    }

    private bool TryTrackCandidate(Rect candidate, Mat frame, Mat? gray, Size frameSize)
    {
        if (!TryAcceptDetectionCandidate(candidate, frameSize))
        {
            return false;
        }

        _missedDetections = 0;
        var faceGray = ExtractFaceGray(gray, frame, candidate);
        UpdateTrackingTemplate(faceGray, candidate);
        return true;
    }

    private bool TryAcceptDetectionCandidate(Rect candidate, Size frameSize)
    {
        if (_lastFace is null)
        {
            ResetPendingDetection();
            return true;
        }

        if (IsCandidateCloseToLastFace(candidate, _lastFace.Value, frameSize))
        {
            ResetPendingDetection();
            return true;
        }

        if (_pendingDetection is not null && ComputeIoU(candidate, _pendingDetection.Value) >= DetectionPendingIoUThreshold)
        {
            _pendingDetectionStreak++;
        }
        else
        {
            _pendingDetection = candidate;
            _pendingDetectionStreak = 1;
        }

        if (_pendingDetectionStreak >= DetectionContinuityStreakThreshold)
        {
            ResetPendingDetection();
            return true;
        }

        return false;
    }

    private static bool IsCandidateCloseToLastFace(Rect candidate, Rect lastFace, Size frameSize)
    {
        if (ComputeIoU(candidate, lastFace) >= DetectionContinuityIoUThreshold)
        {
            return true;
        }

        var centerDistance = ComputeNormalizedCenterDistance(candidate, lastFace, frameSize);
        return centerDistance <= DetectionContinuityCenterDistanceThreshold;
    }

    private static double ComputeNormalizedCenterDistance(Rect a, Rect b, Size frameSize)
    {
        var safeWidth = Math.Max(1d, frameSize.Width);
        var safeHeight = Math.Max(1d, frameSize.Height);

        var aCenterX = (a.X + a.Width / 2d) / safeWidth;
        var aCenterY = (a.Y + a.Height / 2d) / safeHeight;
        var bCenterX = (b.X + b.Width / 2d) / safeWidth;
        var bCenterY = (b.Y + b.Height / 2d) / safeHeight;

        var dx = aCenterX - bCenterX;
        var dy = aCenterY - bCenterY;
        return Math.Sqrt(dx * dx + dy * dy);
    }

    private void ResetPendingDetection()
    {
        _pendingDetection = null;
        _pendingDetectionStreak = 0;
    }

    private void UpdateTrackingTemplate(Mat faceGray, Rect face)
    {
        _trackingTemplate?.Dispose();
        _trackingTemplate = null;
        ResetTemplateMatchState();

        if (face.Width <= 0 || face.Height <= 0 || faceGray.Empty())
        {
            faceGray.Dispose();
            return;
        }

        var template = faceGray;
        var needsResize = template.Width > MaxTemplateDimension || template.Height > MaxTemplateDimension;
        if (needsResize)
        {
            var width = Math.Max(1, Math.Min(MaxTemplateDimension, template.Width));
            var height = Math.Max(1, Math.Min(MaxTemplateDimension, template.Height));
            var resized = new Mat();
            Cv2.Resize(template, resized, new Size(width, height), 0, 0, InterpolationFlags.Area);
            template.Dispose();
            template = resized;
        }

        _trackingTemplate = template;
    }

    private void ResetTemplateMatchState()
    {
        _lastTemplateMatch = null;
        _templateMatchStreak = 0;
    }

    private static Mat ExtractFaceGray(Mat? grayFrame, Mat frame, Rect face)
    {
        if (face.Width <= 0 || face.Height <= 0)
        {
            return new Mat();
        }

        if (grayFrame is not null)
        {
            using var roi = new Mat(grayFrame, face);
            if (roi.Empty())
            {
                return new Mat();
            }

            return roi.Clone();
        }

        using var faceRegion = new Mat(frame, face);
        if (faceRegion.Empty())
        {
            return new Mat();
        }

        var faceGray = new Mat();
        Cv2.CvtColor(faceRegion, faceGray, ColorConversionCodes.BGR2GRAY);
        Cv2.EqualizeHist(faceGray, faceGray);
        return faceGray;
    }
}
