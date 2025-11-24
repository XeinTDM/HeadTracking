using HeadTracking.Models;
using OpenCvSharp;
using System.Management;

namespace HeadTracking.Services;

public sealed class CameraService : IDisposable
{
    private const int MaxDeviceProbes = 8;

    private readonly SemaphoreSlim _stateLock = new(1, 1);
    private CancellationTokenSource? _captureCts;
    private Task? _captureTask;
    private VideoCapture? _capture;
    private bool _disposed;

    public event EventHandler<Mat>? FrameCaptured;

    public async Task<IReadOnlyList<CameraDevice>> GetConnectedCamerasAsync(CancellationToken token)
    {
        return await Task.Run(() =>
        {
            var names = GetDeviceNames();
            var devices = new List<CameraDevice>();
            var seenIndexes = new HashSet<int>();

            foreach (var api in PreferredApis.Distinct())
            {
                if (token.IsCancellationRequested)
                {
                    token.ThrowIfCancellationRequested();
                }

                for (var index = 0; index < MaxDeviceProbes; index++)
                {
                    if (token.IsCancellationRequested)
                    {
                        token.ThrowIfCancellationRequested();
                    }

                    if (seenIndexes.Contains(index))
                    {
                        continue;
                    }

                    using var probe = new VideoCapture(index, api);
                    if (!probe.IsOpened())
                    {
                        continue;
                    }

                    seenIndexes.Add(index);
                    var name = names.ElementAtOrDefault(devices.Count) ?? $"Camera {index + 1}";
                    devices.Add(new CameraDevice(index, name));

                    if (devices.Count >= MaxDeviceProbes)
                    {
                        break;
                    }
                }

                if (devices.Count >= MaxDeviceProbes)
                {
                    break;
                }
            }

            return (IReadOnlyList<CameraDevice>)devices;
        }, token);
    }

    public async Task StartAsync(CameraDevice device, CancellationToken token)
    {
        await _stateLock.WaitAsync(token);
        try
        {
            token.ThrowIfCancellationRequested();
            await StopInternalAsync();

            _captureCts = CancellationTokenSource.CreateLinkedTokenSource(token);
            _capture = await OpenCaptureAsync(device.Index, _captureCts.Token);

            _captureTask = Task.Run(() => CaptureLoop(_captureCts.Token), _captureCts.Token);
        }
        finally
        {
            _stateLock.Release();
        }
    }

    public async Task StopAsync()
    {
        await _stateLock.WaitAsync();
        try
        {
            await StopInternalAsync();
        }
        finally
        {
            _stateLock.Release();
        }
    }

    private void CaptureLoop(CancellationToken token)
    {
        while (!token.IsCancellationRequested)
        {
            try
            {
                var frame = new Mat();
                var reader = _capture;

                if (reader is null || !reader.Read(frame) || frame.Empty())
                {
                    frame.Dispose();
                    Thread.Yield();
                    continue;
                }

                var handler = FrameCaptured;
                if (handler is null)
                {
                    frame.Dispose();
                    continue;
                }

                try
                {
                    handler.Invoke(this, frame);
                }
                catch
                {
                    frame.Dispose();
                }
            }
            catch
            {
                Thread.Yield();
            }
        }
    }

    private static List<string> GetDeviceNames()
    {
        var names = new List<string>();
        try
        {
            using var searcher = new ManagementObjectSearcher("SELECT Name FROM Win32_PnPEntity WHERE PNPClass = 'Image'");
            foreach (var device in searcher.Get())
            {
                var name = device["Name"]?.ToString();
                if (!string.IsNullOrWhiteSpace(name))
                {
                    names.Add(name.Trim());
                }
            }
        } catch { }

        return names;
    }

    private async Task StopInternalAsync()
    {
        if (_captureCts is null && _captureTask is null && _capture is null) { return; }

        try
        {
            _captureCts?.Cancel();

            if (_captureTask is not null)
            {
                await Task.WhenAny(_captureTask, Task.Delay(1500));
            }
        }
        finally
        {
            _captureCts?.Dispose();
            _capture?.Release();
            _capture?.Dispose();
            _captureTask = null;
            _captureCts = null;
            _capture = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) { return; }

        _disposed = true;
        StopAsync().GetAwaiter().GetResult();
        _stateLock.Dispose();
    }

    private static readonly VideoCaptureAPIs[] PreferredApis =
    [
        VideoCaptureAPIs.DSHOW,
        VideoCaptureAPIs.MSMF,
        VideoCaptureAPIs.ANY
    ];

    private async Task<VideoCapture> OpenCaptureAsync(int index, CancellationToken token)
    {
        foreach (var api in PreferredApis.Distinct())
        {
            token.ThrowIfCancellationRequested();

            var capture = new VideoCapture(index, api);
            if (!capture.IsOpened())
            {
                capture.Dispose();
                continue;
            }

            ConfigureCapture(capture);

            var warmedUp = await WarmupCaptureAsync(capture, token);
            if (warmedUp)
            {
                return capture;
            }

            capture.Release();
            capture.Dispose();
        }

        throw new InvalidOperationException("Unable to open camera.");
    }

    private static void ConfigureCapture(VideoCapture capture)
    {
        _ = capture.Set(VideoCaptureProperties.BufferSize, 1);
        _ = capture.Set(VideoCaptureProperties.FourCC, VideoWriter.FourCC('M', 'J', 'P', 'G'));
        _ = capture.Set(VideoCaptureProperties.ConvertRgb, 1);
        _ = capture.Set(VideoCaptureProperties.FrameWidth, 1280);
        _ = capture.Set(VideoCaptureProperties.FrameHeight, 720);
        _ = capture.Set(VideoCaptureProperties.Fps, 60);
    }

    private static async Task<bool> WarmupCaptureAsync(VideoCapture capture, CancellationToken token)
    {
        for (var attempt = 0; attempt < 8; attempt++)
        {
            token.ThrowIfCancellationRequested();

            using var frame = new Mat();
            if (capture.Read(frame) && !frame.Empty()) { return true; }

            await Task.Delay(30, token);
        }

        return false;
    }
}
