# Project Overview
- WPF desktop application targeting `.NET 10.0-windows` in C# with nullable references and implicit usings enabled.
- Uses `HeadTracking.slnx` and `HeadTracking.csproj` (`<UseWPF>true</UseWPF>`); entry point lives in `App.xaml` and `MainWindow.xaml`.

# Setup / Build & Run
- Restore dependencies: `dotnet restore`.
- Build (Debug): `dotnet build HeadTracking.csproj`.
- Run: `dotnet run --project HeadTracking.csproj`.
- Build (Release): `dotnet build HeadTracking.csproj -c Release`.
- Publish (framework-dependent Windows x64): `dotnet publish HeadTracking.csproj -c Release -r win-x64 --self-contained false`.
- Clean artifacts: `dotnet clean HeadTracking.csproj`.

# File-scoped Checks
- Full type/analyzer pass: `dotnet build HeadTracking.csproj -warnaserror -p:RunAnalyzers=true`.
- Format everything: `dotnet format`.
- Format a specific file: `dotnet format --include <path/to/File.cs|File.xaml>`.
- Run analyzers for specific files: `dotnet format analyzers --include <path/to/File.cs>`.

# Code Style & Conventions
- Language: modern C# (nullable on). Avoid `dynamic`/suppressed nullability unless unavoidable.
- Naming: PascalCase for types/members, camelCase for locals/parameters, `_camelCase` for private fields, `ICommand` implementations end with `Command`.
- Prefer `async/await`; keep async work off the UI thread and dispatch UI updates via `Dispatcher`.
- Keep presentation in XAML; keep code-behind light and bind through view models (`INotifyPropertyChanged`, `ObservableCollection<T>`, `ICommand`).
- Share styling via resource dictionaries; avoid hardcoded colors/sizes in XAML when reusable.
- Treat compiler/analyzer warnings as errors.

# Project Structure
- `App.xaml` / `App.xaml.cs`: application bootstrap and resources.
- `MainWindow.xaml` / `MainWindow.xaml.cs`: primary window layout and event handlers.
- `AssemblyInfo.cs`: assembly-level attributes.
- `bin/`, `obj/`: build outputs (generated).

# Testing Guidelines
- Add tests for non-UI logic using `xUnit` (preferred) or MSTest in a sibling test project (e.g., `HeadTracking.Tests`) referencing `HeadTracking.csproj`.
- Keep UI code testable by pushing logic into view models/services.
- Run all tests: `dotnet test`.
- For new logic, add targeted tests and keep them fast/deterministic.

# Do’s & Don’ts
- Do keep UI-thread affinity in mind; use `Dispatcher.InvokeAsync`/`DispatcherTimer` for UI-bound work.
- Do validate nullability and guard against `null` inputs.
- Do keep configuration/secrets out of source (use environment or user secrets).
- Don’t hardcode machine-specific paths or absolute resource URIs.
- Don’t mix UI logic with business logic; avoid large code-behind methods.

# Security
- Never commit secrets (API keys, tokens, certificates); prefer environment variables or local secret stores.
- When adding telemetry or IO, keep file access inside user profile/app data paths and handle failures gracefully.

# External References
- .NET docs: https://learn.microsoft.com/dotnet
- WPF docs: https://learn.microsoft.com/dotnet/desktop/wpf
- xUnit docs: https://xunit.net/docs
