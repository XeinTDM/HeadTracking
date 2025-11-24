using System;
using System.ComponentModel;
using System.Windows;
using HeadTracking.ViewModels;

namespace HeadTracking;

public partial class MainWindow : Window
{
    private readonly MainViewModel _viewModel;
    private bool _cleanupComplete;

    public MainWindow()
    {
        InitializeComponent();
        _viewModel = new MainViewModel();
        DataContext = _viewModel;
    }

    protected override async void OnClosing(CancelEventArgs e)
    {
        if (_cleanupComplete)
        {
            base.OnClosing(e);
            return;
        }

        e.Cancel = true;

        try
        {
            await _viewModel.DisposeAsync();
        }
        catch
        {
        }

        _cleanupComplete = true;
        Close();
    }
}
