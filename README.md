# HeadTracking
Desktop head-tracking demo built with WPF (.NET 10) that streams webcam frames, detects faces via ONNX models, and highlights the tracked point and bounding box in a responsive overlay.

## Highlights
- **Live camera UX** – `MainViewModel` orchestrates the stream state, FPS counter, accuracy scoring, and UI overlays (waiting, paused, no-face) while exposing commands to refresh devices and toggle streaming.
- **Robust tracking pipeline** – `CameraService` enumerates webcams through OpenCV’s APIs, `HeadTrackingService` combines MediaPipe-style detection + template matching + ONNX landmark inference, and the UI draws normalized dots/rectangles via converters.
- **Graceful recovery** – The app monitors frame freshness, auto-restarts the capture if frames become stale, and falls back to forehead-based tracking when landmarks are missing.
- **Tests** – `tests/HeadTracking.Tests` covers `CameraService` lifecycle behaviors and key `HeadTrackingService` heuristics (template matching, pending detection, fallback states) using fixture imagery.

## Prerequisites
- Windows with a supported webcam (DirectShow / Media Foundation).
- .NET 10 SDK (desktop workload) and OpenCV/OpenNI prerequisites handled by `OpenCvSharp4.runtime.win`.
- The ONNX weights in `Assets/face_landmark.onnx` and `Assets/face_detection_short_range.onnx` are copied to output automatically.

## Building & Running
1. Restore dependencies:
   ```bash
   dotnet restore
   ```
2. Build the WPF app:
   ```bash
   dotnet build HeadTracking.csproj
   ```
3. Run for development:
   ```bash
   dotnet run --project HeadTracking.csproj
   ```
4. Publish a release build (optional):
   ```bash
   dotnet publish HeadTracking.csproj -c Release -r win-x64 --self-contained false
   ```
5. Clean artifacts:
   ```bash
   dotnet clean HeadTracking.csproj
   ```

## Testing
- Run the unit suite:
  ```bash
  dotnet test tests/HeadTracking.Tests/HeadTracking.Tests.csproj
  ```
- Tests exercise camera discovery helpers and template-matching fallbacks using the `blank.png` fixture under `tests/fixtures`.

## Key Structure
- `App.xaml(.cs)` – bootstraps WPF resources and sets the main window data context.
- `MainWindow.xaml` – defines the dark-glass UI, status chips, buttons, camera selector, and overlay canvas.
- `ViewModels/MainViewModel.cs` – responds to camera/stream events, feeds `WriteableBitmap` frames, and exposes overlay properties/menu state.
- `Services/CameraService.cs` – enumerates devices, warms capture, reads frames on a loop, and raises `FrameCaptured`.
- `Services/HeadTrackingService.*` – loads OnnxRuntime sessions for detection/landmarks, runs filtered template matching, and normalizes gaze points.
- `Converters/` – translate normalized points/rects into canvas pixels for overlays.
- `tests/HeadTracking.Tests` – xUnit tests plus `TestUtilities` for locating fixtures and repository assets.

## Troubleshooting
- If no webcams appear, close other apps that own the device, then hit **Refresh devices** or restart the app.
- “Waiting for frames” indicates OpenCV cannot deliver images; try another capture mode (DirectShow/MediaFoundation) or adjust the camera driver.
- Accuracy relies on the ONNX models; keep the assets in `Assets/` so they copy to the build output.

