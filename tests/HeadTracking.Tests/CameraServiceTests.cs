using HeadTracking.Services;
using Xunit;

namespace HeadTracking.Tests;

public sealed class CameraServiceTests : IDisposable
{
    private readonly CameraService _service = new();

    public void Dispose() => _service.Dispose();

    [Fact]
    public async Task StopAsync_WhenNotStreaming_CompletesGracefully()
    {
        await _service.StopAsync();
    }

    [Fact]
    public async Task GetConnectedCamerasAsync_CanceledToken_ThrowsTaskCanceledException()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<TaskCanceledException>(
            () => _service.GetConnectedCamerasAsync(cts.Token));
    }
}
