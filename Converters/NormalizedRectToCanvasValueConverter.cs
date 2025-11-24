using System.Globalization;
using System.Windows;
using System.Windows.Data;

namespace HeadTracking.Converters;

public sealed class NormalizedRectToCanvasValueConverter : IMultiValueConverter
{
    public object Convert(object[] values, Type targetType, object parameter, CultureInfo culture)
    {
        if (values.Length < 3 || values[0] is not Rect rect || values[1] is not double canvasWidth || values[2] is not double canvasHeight)
        {
            return 0d;
        }

        if (double.IsNaN(canvasWidth) || double.IsNaN(canvasHeight) || canvasWidth <= 0 || canvasHeight <= 0)
        {
            return 0d;
        }

        var axis = parameter?.ToString()?.ToUpperInvariant();
        var clamped = new Rect(
            Math.Clamp(rect.X, 0d, 1d),
            Math.Clamp(rect.Y, 0d, 1d),
            Math.Clamp(rect.Width, 0d, 1d),
            Math.Clamp(rect.Height, 0d, 1d));

        return axis switch
        {
            "X" => clamped.X * canvasWidth,
            "Y" => clamped.Y * canvasHeight,
            "WIDTH" => clamped.Width * canvasWidth,
            "HEIGHT" => clamped.Height * canvasHeight,
            _ => 0d
        };
    }

    public object[] ConvertBack(object value, Type[] targetTypes, object parameter, CultureInfo culture) =>
        throw new NotSupportedException();
}
