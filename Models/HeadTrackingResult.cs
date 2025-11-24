using System.Windows;

namespace HeadTracking.Models;

public sealed record HeadTrackingResult(bool IsTracked, Point NormalizedPoint, Rect? NormalizedFace)
{
    public static HeadTrackingResult Failed() => new(false, new Point(0, 0), null);
}
