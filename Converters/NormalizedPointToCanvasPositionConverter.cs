using System.Globalization;
using System.Windows;
using System.Windows.Data;

namespace HeadTracking.Converters;

public sealed class NormalizedPointToCanvasPositionConverter : IMultiValueConverter
{
    public object Convert(object[] values, Type targetType, object parameter, CultureInfo culture)
    {
        if (values.Length < 3)
        {
            return 0d;
        }

        var hasPoint = values[0] is Point point;
        var axis = parameter?.ToString();

        if (!hasPoint || axis is null || values[1] is not double width || values[2] is not double height)
        {
            return 0d;
        }

        if (double.IsNaN(width) || double.IsNaN(height) || width <= 0 || height <= 0)
        {
            return 0d;
        }

        var clampedX = Math.Clamp(point.X, 0d, 1d);
        var clampedY = Math.Clamp(point.Y, 0d, 1d);

        return axis.Equals("Y", StringComparison.OrdinalIgnoreCase)
            ? clampedY * height
            : clampedX * width;
    }

    public object[] ConvertBack(object value, Type[] targetTypes, object parameter, CultureInfo culture) =>
        throw new NotSupportedException();
}
