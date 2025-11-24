using System.Reflection;
using HeadTracking.Services;
using OpenCvSharp;
using Xunit;

namespace HeadTracking.Tests;

public sealed class HeadTrackingServiceTests
{
    [Fact]
    public void Track_BlankFixture_ReturnsFailure()
    {
        using var service = CreateService();
        using var frame = CreateTestFrame();

        var result = service.Track(frame, CancellationToken.None);

        Assert.False(result.IsTracked);
    }

    [Fact]
    public void Track_WithLastFaceFallback_ReturnsTracked()
    {
        using var service = CreateService();
        using var frame = CreateTestFrame();

        SetLastFace(service, new Rect(10, 10, 40, 40));

        var result = service.Track(frame, CancellationToken.None);

        Assert.True(result.IsTracked);
        Assert.NotNull(result.NormalizedFace);
    }

    [Fact]
    public void TryTemplateMatch_CreatesDetectionAfterStreakThreshold()
    {
        using var service = CreateService();
        SetLastFace(service, new Rect(20, 20, 30, 30));

        var template = new Mat(16, 16, MatType.CV_8UC1, Scalar.All(200));
        SetTrackingTemplate(service, template);

        using var gray = new Mat(200, 200, MatType.CV_8UC1, Scalar.All(200));
        var method = typeof(HeadTrackingService).GetMethod("TryTemplateMatch", InstanceFlags)!;

        var firstResult = method.Invoke(service, new object[] { gray, new Size(gray.Width, gray.Height) });
        var first = firstResult is Rect rectFirst ? rectFirst : (Rect?)null;
        Assert.Null(first);
        Assert.Equal(1, GetPrivateField<int>(service, "_templateMatchStreak"));

        var secondResult = method.Invoke(service, new object[] { gray, new Size(gray.Width, gray.Height) });
        var second = secondResult is Rect rectSecond ? rectSecond : (Rect?)null;
        Assert.NotNull(second);
        Assert.Equal(0, GetPrivateField<int>(service, "_templateMatchStreak"));
    }

    [Fact]
    public void TryAcceptDetectionCandidate_DelaysAcceptanceUntilPendingStreak()
    {
        using var service = CreateService();
        SetLastFace(service, new Rect(10, 10, 15, 15));

        var candidate = new Rect(200, 200, 20, 20);
        var method = typeof(HeadTrackingService).GetMethod("TryAcceptDetectionCandidate", InstanceFlags)!;
        var frameSize = new Size(400, 400);

        var firstAccepted = method.Invoke(service, new object[] { candidate, frameSize }) is bool firstBool && firstBool;
        Assert.False(firstAccepted);
        Assert.Equal(1, GetPrivateField<int>(service, "_pendingDetectionStreak"));

        var secondAccepted = method.Invoke(service, new object[] { candidate, frameSize }) is bool secondBool && secondBool;
        Assert.True(secondAccepted);
        Assert.Equal(0, GetPrivateField<int>(service, "_pendingDetectionStreak"));
        Assert.Null(GetPrivateField<Rect?>(service, "_pendingDetection"));
    }

    [Fact]
    public void TryAcceptDetectionCandidate_AcceptsImmediatelyWhenCloseToLastFace()
    {
        using var service = CreateService();
        var lastFace = new Rect(50, 50, 20, 20);
        SetLastFace(service, lastFace);

        var candidate = new Rect(52, 52, 18, 18);
        var method = typeof(HeadTrackingService).GetMethod("TryAcceptDetectionCandidate", InstanceFlags)!;
        var frameSize = new Size(200, 200);

        var accepted = method.Invoke(service, new object[] { candidate, frameSize }) is bool acceptedBool && acceptedBool;
        Assert.True(accepted);
        Assert.Equal(0, GetPrivateField<int>(service, "_pendingDetectionStreak"));
        Assert.Null(GetPrivateField<Rect?>(service, "_pendingDetection"));
    }

    private static Mat CreateTestFrame()
    {
        var frame = Cv2.ImRead(TestUtilities.GetFixturePath("blank.png"), ImreadModes.Color);
        if (!frame.Empty())
        {
            return frame;
        }

        frame.Dispose();
        return new Mat(1, 1, MatType.CV_8UC3, Scalar.All(0));
    }

    private static HeadTrackingService CreateService() => new(
        TestUtilities.GetRepositoryPath("Assets", "face_landmark.onnx"),
        TestUtilities.GetRepositoryPath("Assets", "face_detection_short_range.onnx"));

    private static void SetLastFace(HeadTrackingService service, Rect face)
    {
        var type = typeof(HeadTrackingService);
        type.GetField("_lastFace", BindingFlags.Instance | BindingFlags.NonPublic)?
            .SetValue(service, face);
        type.GetField("_missedDetections", BindingFlags.Instance | BindingFlags.NonPublic)?
            .SetValue(service, 0);
    }

    private static void SetTrackingTemplate(HeadTrackingService service, Mat template)
    {
        var field = typeof(HeadTrackingService).GetField("_trackingTemplate", InstanceFlags)!;
        (field.GetValue(service) as Mat)?.Dispose();
        field.SetValue(service, template);
    }

    private static T? GetPrivateField<T>(HeadTrackingService service, string name)
    {
        var field = typeof(HeadTrackingService).GetField(name, InstanceFlags)!;
        return (T?)field.GetValue(service);
    }

    private static readonly BindingFlags InstanceFlags = BindingFlags.Instance | BindingFlags.NonPublic;
}
