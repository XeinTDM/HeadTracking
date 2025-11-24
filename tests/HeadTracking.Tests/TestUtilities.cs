namespace HeadTracking.Tests;

internal static class TestUtilities
{
    public static string RepositoryRoot { get; } = DiscoverRepositoryRoot();

    public static string GetFixturePath(string fileName) => Path.Combine(RepositoryRoot, "tests", "fixtures", fileName);

    public static string GetRepositoryPath(params string[] segments)
    {
        var pathSegments = new string[segments.Length + 1];
        pathSegments[0] = RepositoryRoot;
        Array.Copy(segments, 0, pathSegments, 1, segments.Length);
        return Path.Combine(pathSegments);
    }

    private static string DiscoverRepositoryRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (File.Exists(Path.Combine(directory.FullName, "HeadTracking.csproj")))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        throw new InvalidOperationException("Unable to locate repository root. Ensure tests run from within the repo.");
    }
}
