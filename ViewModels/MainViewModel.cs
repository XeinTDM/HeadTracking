using HeadTracking.Commands;
using HeadTracking.Models;
using HeadTracking.Services;
using OpenCvSharp;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using WindowsPoint = System.Windows.Point;
using WindowsRect = System.Windows.Rect;

namespace HeadTracking.ViewModels;

public sealed class MainViewModel : ViewModelBase, IDisposable, IAsyncDisposable
{
    private readonly CameraService _cameraService;
    private readonly HeadTrackingService _headTrackingService;
    private readonly Dispatcher _dispatcher;
    private readonly SemaphoreSlim _cameraSwitchLock = new(1, 1);
    private readonly SemaphoreSlim _inferenceGate = new(1, 1);
    private readonly CancellationTokenSource _lifecycleCts = new();
    private readonly Stopwatch _fpsStopwatch = Stopwatch.StartNew();
    private readonly TimeSpan _fpsWindow = TimeSpan.FromSeconds(1);
    private readonly TimeSpan _devicePollingInterval = TimeSpan.FromSeconds(2);
    private readonly TimeSpan _frameHealthInterval = TimeSpan.FromMilliseconds(400);
    private readonly TimeSpan _frameStaleThreshold = TimeSpan.FromSeconds(3);
    private readonly TimeSpan _trackingHoldDuration = TimeSpan.FromMilliseconds(350);
    private readonly AsyncRelayCommand _refreshCommand;
    private readonly AsyncRelayCommand _toggleStreamingCommand;
    private CancellationTokenSource? _pollingCts;
    private DispatcherTimer? _healthTimer;
    private Task _recoveryTask = Task.CompletedTask;
    private WriteableBitmap? _bitmap;
    private CameraDevice? _selectedCamera;
    private string _statusMessage = "Initializing camera...";
    private WindowsPoint? _trackingPoint;
    private WindowsRect? _faceBox;
    private string _frameInfo = "-";
    private double _framesPerSecond;
    private int _renderingFlag;
    private int _missingDevicePolls;
    private const double AccuracySmoothing = 0.08;
    private double _accuracyScore;
    private double _accuracyPercentage;
    private int _frameCounter;
    private DateTime _lastFrameReceivedUtc = DateTime.MinValue;
    private DateTime _lastTrackingUtc = DateTime.MinValue;
    private bool _suppressSelectionChanged;
    private bool _isStreaming;
    private bool _userPaused;
    private bool _isRecovering;
    private bool _isFrameStale;
    private bool _disposed;

    public MainViewModel()
    {
        _dispatcher = Dispatcher.CurrentDispatcher;

        var basePath = AppDomain.CurrentDomain.BaseDirectory;
        var modelPath = System.IO.Path.Combine(basePath, "Assets", "face_landmark.onnx");
        var detectorPath = System.IO.Path.Combine(basePath, "Assets", "face_detection_short_range.onnx");

        _cameraService = new CameraService();
        _headTrackingService = new HeadTrackingService(modelPath, detectorPath);

        _cameraService.FrameCaptured += OnFrameCaptured;

        _refreshCommand = new AsyncRelayCommand(() => RefreshDevicesAsync(), () => !_disposed);
        _toggleStreamingCommand = new AsyncRelayCommand(ToggleStreamingAsync, CanToggleStreaming);
        RefreshCommand = _refreshCommand;
        ToggleStreamingCommand = _toggleStreamingCommand;

        StartHealthMonitor();
        _ = InitializeAsync();
    }

    public ObservableCollection<CameraDevice> Cameras { get; } = new();
    public ICommand RefreshCommand { get; }
    public ICommand ToggleStreamingCommand { get; }

    public CameraDevice? SelectedCamera
    {
        get => _selectedCamera;
        set
        {
            var changed = SetProperty(ref _selectedCamera, value);
            if (!changed || value is null)
            {
                return;
            }

            if (_suppressSelectionChanged)
            {
                return;
            }

            _ = SwitchCameraAsync(value);
        }
    }

    public bool IsStreaming => _isStreaming;
    public bool IsPaused => _userPaused;
    public bool IsTrackingActive => _isStreaming && !_userPaused;
    public string ToggleStreamingLabel => _isStreaming ? "Pause" : "Start";
    public string StreamingStateLabel => _isStreaming ? "Live" : _userPaused ? "Paused" : "Idle";

    public double FramesPerSecond
    {
        get => _framesPerSecond;
        private set => SetProperty(ref _framesPerSecond, value);
    }

    public string FrameInfo
    {
        get => _frameInfo;
        private set => SetProperty(ref _frameInfo, value);
    }

    public double AccuracyPercentage
    {
        get => _accuracyPercentage;
        private set
        {
            if (SetProperty(ref _accuracyPercentage, value))
            {
                RaisePropertyChanged(nameof(AccuracyDisplay));
            }
        }
    }

    public string AccuracyDisplay => $"Accuracy: {AccuracyPercentage:F0}%";

    public WriteableBitmap? VideoFrame
    {
        get => _bitmap;
        private set => SetProperty(ref _bitmap, value);
    }

    public WindowsPoint? TrackingPoint
    {
        get => _trackingPoint;
        private set
        {
            if (SetProperty(ref _trackingPoint, value))
            {
                RaisePropertyChanged(nameof(IsDotVisible));
            }
        }
    }

    public WindowsRect? FaceBox
    {
        get => _faceBox;
        private set
        {
            if (SetProperty(ref _faceBox, value))
            {
                RaisePropertyChanged(nameof(IsFaceVisible));
            }
        }
    }

    public bool IsFaceVisible => FaceBox.HasValue;
    public bool IsDotVisible => TrackingPoint.HasValue;
    public string StatusMessage
    {
        get => _statusMessage;
        private set => SetProperty(ref _statusMessage, value);
    }

    public bool IsCameraAvailable => Cameras.Count > 0;
    public bool HasMultipleCameras => Cameras.Count > 1;
    public bool ShowNoCameraMessage => !IsCameraAvailable;

    public bool IsFrameStale
    {
        get => _isFrameStale;
        private set
        {
            if (SetProperty(ref _isFrameStale, value))
            {
                RaiseOverlayStateChanged();
            }
        }
    }

    public bool ShowPausedOverlay => _userPaused && _isStreaming;
    public bool ShowWaitingForFrame => _isStreaming && !_userPaused && _isFrameStale;
    public bool ShowNoFaceTracked => _isStreaming && !_userPaused && !_isFrameStale && !HasRecentTracking;
    private bool CanToggleStreaming() => !_disposed && (_isStreaming || IsCameraAvailable);

    private async Task InitializeAsync()
    {
        _pollingCts = CancellationTokenSource.CreateLinkedTokenSource(_lifecycleCts.Token);

        await RefreshDevicesAsync();
        _ = Task.Run(() => PollForDevicesAsync(_pollingCts.Token), _pollingCts.Token);
    }

    private void StartHealthMonitor()
    {
        _healthTimer = new DispatcherTimer(_frameHealthInterval, DispatcherPriority.Background, EvaluateFrameHealth, _dispatcher);
        _healthTimer.Start();
    }

    private void EvaluateFrameHealth(object? sender, EventArgs e)
    {
        if (!_isStreaming || _userPaused)
        {
            if (IsFrameStale)
            {
                IsFrameStale = false;
            }

            return;
        }

        var isStale = _lastFrameReceivedUtc == DateTime.MinValue ||
                      DateTime.UtcNow - _lastFrameReceivedUtc > _frameStaleThreshold;

        if (IsFrameStale != isStale)
        {
            IsFrameStale = isStale;
            UpdateStreamingStatus();
            if (isStale)
            {
                _ = AttemptRecoverAsync();
            }
        }
    }

    private void MarkFrameReceived()
    {
        _lastFrameReceivedUtc = DateTime.UtcNow;
        if (IsFrameStale)
        {
            IsFrameStale = false;
            UpdateStreamingStatus();
        }
    }

    private void ResetFrameHealth()
    {
        _lastFrameReceivedUtc = DateTime.MinValue;
        IsFrameStale = false;
    }

    private void ResetAccuracy()
    {
        _accuracyScore = 0;
        AccuracyPercentage = 0;
    }

    private void UpdateAccuracy(bool isTracked)
    {
        var target = isTracked ? 1d : 0d;
        _accuracyScore += (target - _accuracyScore) * AccuracySmoothing;
        var percent = Math.Clamp(_accuracyScore * 100d, 0d, 100d);
        AccuracyPercentage = percent;
    }

    private bool HasRecentTracking =>
        _lastTrackingUtc != DateTime.MinValue &&
        DateTime.UtcNow - _lastTrackingUtc <= _trackingHoldDuration;

    private void UpdateStreamingStatus()
    {
        if (!_isStreaming || SelectedCamera is null)
        {
            return;
        }

        if (_userPaused)
        {
            StatusMessage = "Paused";
            return;
        }

        if (IsFrameStale)
        {
            StatusMessage = $"Waiting for frames from {SelectedCamera.Name}...";
            return;
        }

        if (!HasRecentTracking)
        {
            StatusMessage = $"No face detected on {SelectedCamera.Name}";
            return;
        }

        StatusMessage = $"Tracking from {SelectedCamera.Name}";
    }

    private void RaiseOverlayStateChanged()
    {
        RaisePropertyChanged(nameof(ShowPausedOverlay));
        RaisePropertyChanged(nameof(ShowWaitingForFrame));
        RaisePropertyChanged(nameof(ShowNoFaceTracked));
    }

    private async Task AttemptRecoverAsync()
    {
        if (_isRecovering || !_isStreaming || _userPaused || _disposed)
        {
            return;
        }

        var camera = SelectedCamera;
        if (camera is null)
        {
            return;
        }

        _isRecovering = true;
        _recoveryTask = RestartCameraAsync(camera);
        await _recoveryTask;
        _isRecovering = false;
    }

    private async Task RestartCameraAsync(CameraDevice camera)
    {
        try
        {
            await StopStreamingAsync($"Reconnecting to {camera.Name}...");
            await SwitchCameraAsync(camera);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            StatusMessage = ex.Message;
        }
    }

    private async Task PollForDevicesAsync(CancellationToken token)
    {
        while (!token.IsCancellationRequested)
        {
            try
            {
                await RefreshDevicesAsync(skipIfStreaming: true);

                await Task.Delay(_devicePollingInterval, token);
            }
            catch (TaskCanceledException)
            {
                break;
            }
        }
    }

    private async Task RefreshDevicesAsync(bool skipIfStreaming = false)
    {
        try
        {
            if (skipIfStreaming && _isStreaming)
            {
                _missingDevicePolls = 0;
                return;
            }

            var devices = await _cameraService.GetConnectedCamerasAsync(_lifecycleCts.Token);
            await _dispatcher.InvokeAsync(() => UpdateDeviceList(devices));

            var selected = SelectedCamera;
            var selectedAvailable = selected is not null && devices.Any(d => d.Index == selected.Index);

            if (_userPaused)
            {
                _missingDevicePolls = 0;
                StatusMessage = devices.Count == 0 ? "Paused - no camera" : "Paused";
                return;
            }

            if (skipIfStreaming && _isStreaming && selectedAvailable)
            {
                _missingDevicePolls = 0;
                return;
            }

            if (_isStreaming && selectedAvailable)
            {
                _missingDevicePolls = 0;
                return;
            }

            if (devices.Count == 0)
            {
                _missingDevicePolls++;
                if (_missingDevicePolls >= 2)
                {
                    await StopStreamingAsync("No camera detected");
                }
                return;
            }

            _missingDevicePolls = 0;

            var next = selectedAvailable ? selected! : devices[0];
            await SwitchCameraAsync(next);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            StatusMessage = ex.Message;
        }
    }

    private void UpdateDeviceList(IReadOnlyList<CameraDevice> devices)
    {
        var toRemove = Cameras.Where(existing => devices.All(d => d.Index != existing.Index)).ToList();
        foreach (var removal in toRemove)
        {
            Cameras.Remove(removal);
        }

        foreach (var device in devices)
        {
            if (Cameras.All(c => c.Index != device.Index))
            {
                Cameras.Add(device);
            }
        }

        if (!_isStreaming && SelectedCamera is not null && devices.All(d => d.Index != SelectedCamera.Index))
        {
            _suppressSelectionChanged = true;
            SelectedCamera = null;
            _suppressSelectionChanged = false;
        }

        RaisePropertyChanged(nameof(IsCameraAvailable));
        RaisePropertyChanged(nameof(HasMultipleCameras));
        RaisePropertyChanged(nameof(ShowNoCameraMessage));
        _toggleStreamingCommand.RaiseCanExecuteChanged();
    }

    private async Task SwitchCameraAsync(CameraDevice device)
    {
        await _cameraSwitchLock.WaitAsync();
        try
        {
            StatusMessage = $"Connecting to {device.Name}...";
            TrackingPoint = null;
            FaceBox = null;
            ResetStats();
            ResetFrameHealth();
            _userPaused = false;
            await Task.Run(async () => await _cameraService.StartAsync(device, _lifecycleCts.Token), _lifecycleCts.Token);
            _lastFrameReceivedUtc = DateTime.UtcNow;
            _lastTrackingUtc = DateTime.UtcNow;

            _suppressSelectionChanged = true;
            SelectedCamera = device;
            _suppressSelectionChanged = false;

            _isStreaming = true;
            UpdateStreamingStatus();
            NotifyStreamingState();
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            _isStreaming = false;
            StatusMessage = ex.Message;
        }
        finally
        {
            _cameraSwitchLock.Release();
            _toggleStreamingCommand.RaiseCanExecuteChanged();
        }
    }

    private async Task StopStreamingAsync(string statusMessage, bool markPaused = false)
    {
        await _cameraSwitchLock.WaitAsync();
        try
        {
            await _cameraService.StopAsync();
            _isStreaming = false;
            _userPaused = markPaused;
            TrackingPoint = null;
            FaceBox = null;
            ResetFrameHealth();
            ResetStats();
            if (!markPaused)
            {
                VideoFrame = null;
            }

            StatusMessage = statusMessage;
        }
        finally
        {
            _cameraSwitchLock.Release();
            NotifyStreamingState();
            _toggleStreamingCommand.RaiseCanExecuteChanged();
        }
    }

    private async Task ToggleStreamingAsync()
    {
        if (_disposed)
        {
            return;
        }

        if (_isStreaming)
        {
            await StopStreamingAsync("Paused", markPaused: true);
            return;
        }

        _userPaused = false;
        NotifyStreamingState();

        var camera = SelectedCamera ?? Cameras.FirstOrDefault();
        if (camera is null)
        {
            StatusMessage = "No camera available to start.";
            return;
        }

        await SwitchCameraAsync(camera);
    }

    private void NotifyStreamingState()
    {
        RaisePropertyChanged(nameof(IsStreaming));
        RaisePropertyChanged(nameof(IsPaused));
        RaisePropertyChanged(nameof(IsTrackingActive));
        RaisePropertyChanged(nameof(ToggleStreamingLabel));
        RaisePropertyChanged(nameof(StreamingStateLabel));
        RaiseOverlayStateChanged();
    }

    private void ResetStats()
    {
        FramesPerSecond = 0;
        FrameInfo = "-";
        ResetAccuracy();
        Interlocked.Exchange(ref _frameCounter, 0);
        _fpsStopwatch.Restart();
        _lastTrackingUtc = DateTime.MinValue;
    }

    private void OnFrameCaptured(object? sender, Mat frame)
    {
        if (_disposed)
        {
            frame.Dispose();
            return;
        }

        MarkFrameReceived();
        CaptureStats(frame);
        var trackingFrame = frame.Clone();
        QueueRendering(frame);
        QueueTracking(trackingFrame);
    }

    private void CaptureStats(Mat frame)
    {
        var frameCount = Interlocked.Increment(ref _frameCounter);
        var elapsed = _fpsStopwatch.Elapsed;
        if (elapsed < _fpsWindow)
        {
            return;
        }

        var fps = Math.Round(frameCount / Math.Max(elapsed.TotalSeconds, 0.001), 1);
        Interlocked.Exchange(ref _frameCounter, 0);
        _fpsStopwatch.Restart();

        var resolution = $"{frame.Width}x{frame.Height}";
        _ = _dispatcher.InvokeAsync(() =>
        {
            FramesPerSecond = fps;
            FrameInfo = resolution;
        }, DispatcherPriority.Background);
    }

    private void QueueRendering(Mat frame)
    {
        if (Interlocked.CompareExchange(ref _renderingFlag, 1, 0) != 0)
        {
            frame.Dispose();
            return;
        }

        _ = _dispatcher.InvokeAsync(() =>
        {
            try
            {
                RenderFrame(frame);
            }
            finally
            {
                frame.Dispose();
                Interlocked.Exchange(ref _renderingFlag, 0);
            }
        }, DispatcherPriority.Send);
    }

    private void RenderFrame(Mat frame)
    {
        var width = frame.Width;
        var height = frame.Height;

        if (_bitmap is null || _bitmap.PixelWidth != width || _bitmap.PixelHeight != height)
        {
            VideoFrame = new WriteableBitmap(width, height, 96, 96, PixelFormats.Bgra32, null);
        }

        var targetBitmap = _bitmap;
        if (targetBitmap is null)
        {
            return;
        }

        Mat? converted = null;
        var source = frame;

        try
        {
            var channels = frame.Channels();
            if (channels != 4)
            {
                converted = new Mat();
                Cv2.CvtColor(frame, converted, channels == 1 ? ColorConversionCodes.GRAY2BGRA : ColorConversionCodes.BGR2BGRA);
                source = converted;
            }

            if (!source.IsContinuous())
            {
                var contiguous = new Mat();
                source.CopyTo(contiguous);
                converted?.Dispose();
                converted = contiguous;
                source = contiguous;
            }

            var stride = (int)source.Step();
            var rect = new Int32Rect(0, 0, source.Width, source.Height);
            targetBitmap.WritePixels(rect, source.Data, stride * source.Rows, stride);
        }
        finally
        {
            converted?.Dispose();
        }
    }

    private void QueueTracking(Mat frame)
    {
        if (!_inferenceGate.Wait(0))
        {
            frame.Dispose();
            return;
        }

        _ = Task.Run(() =>
        {
            try
            {
                var result = _headTrackingService.Track(frame, _lifecycleCts.Token);
                _ = _dispatcher.InvokeAsync(() => ApplyTracking(result), DispatcherPriority.Send);
            }
            catch (OperationCanceledException)
            {
            }
            finally
            {
                frame.Dispose();
                _inferenceGate.Release();
            }
        }, _lifecycleCts.Token);
    }

    private void ApplyTracking(HeadTrackingResult result)
    {
        UpdateAccuracy(result.IsTracked);
        if (result.IsTracked)
        {
            _lastTrackingUtc = DateTime.UtcNow;
            TrackingPoint = result.NormalizedPoint;
            FaceBox = AdjustFaceBoxToVertical(result.NormalizedFace);
        }
        else
        {
            var elapsed = _lastTrackingUtc == DateTime.MinValue
                ? TimeSpan.MaxValue
                : DateTime.UtcNow - _lastTrackingUtc;

            if (elapsed > _trackingHoldDuration)
            {
                _lastTrackingUtc = DateTime.MinValue;
                TrackingPoint = null;
                FaceBox = null;
            }
        }

        UpdateStreamingStatus();
        RaiseOverlayStateChanged();
    }

    private static WindowsRect? AdjustFaceBoxToVertical(WindowsRect? faceBox)
    {
        if (faceBox is null)
        {
            return null;
        }

        const double widthToHeightRatio = 0.6;
        var normalizedHeight = Math.Clamp(faceBox.Value.Height, 0d, 1d);
        var normalizedWidth = Math.Clamp(faceBox.Value.Width, 0d, 1d);
        var targetWidth = Math.Min(normalizedWidth, normalizedHeight * widthToHeightRatio);
        targetWidth = Math.Max(0d, targetWidth);

        var offsetX = (normalizedWidth - targetWidth) * 0.5;
        var normalizedX = Math.Clamp(faceBox.Value.X + offsetX, 0d, Math.Max(0d, 1d - targetWidth));
        var normalizedY = Math.Clamp(faceBox.Value.Y, 0d, Math.Max(0d, 1d - normalizedHeight));

        return new WindowsRect(normalizedX, normalizedY, targetWidth, normalizedHeight);
    }


    public void Dispose() => DisposeAsync().GetAwaiter().GetResult();

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _toggleStreamingCommand.RaiseCanExecuteChanged();
        _refreshCommand.RaiseCanExecuteChanged();
        _cameraService.FrameCaptured -= OnFrameCaptured;

        _pollingCts?.Cancel();
        _lifecycleCts.Cancel();
        _healthTimer?.Stop();

        try
        {
            await StopStreamingAsync("Shutting down");
        }
        catch
        {
        }

        _cameraService.Dispose();
        _headTrackingService.Dispose();
        _cameraSwitchLock.Dispose();
        _inferenceGate.Dispose();
        _pollingCts?.Dispose();
        _healthTimer = null;
        _lifecycleCts.Dispose();
    }
}
