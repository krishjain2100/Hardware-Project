# opens a vcd in gtkwave with a saved view, zooms to [From, To] ns and saves
# a png screenshot of the window. run from system_verilog/.
#   powershell -File demo/capture.ps1 -Vcd demo/waves/x.vcd -Save demo/gtkw/x.gtkw -From 0 -To 2000 -Out shot.png
param(
    [Parameter(Mandatory)] [string] $Vcd,
    [Parameter(Mandatory)] [string] $Save,
    [Parameter(Mandatory)] [string] $Out,
    [Parameter(Mandatory)] [double] $From,
    [Parameter(Mandatory)] [double] $To,
    [double] $Marker = -1,
    [int] $Wait = 4
)

Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win {
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
    public struct RECT { public int Left, Top, Right, Bottom; }
}
"@

# tcl run by gtkwave after loading: zoom (times are in ps, the vcd timescale)
$tcl = Join-Path $env:TEMP "gtkw_view_$PID.tcl"
$lines = @()
if ($To -gt $From) {
    $lines += "gtkwave::setZoomRangeTimes $([int64]($From * 1000)) $([int64]($To * 1000))"
    $lines += "gtkwave::setWindowStartTime $([int64]($From * 1000))"
}
if ($Marker -ge 0) { $lines += "gtkwave::setMarker $([int64]($Marker * 1000))" }
Set-Content -Path $tcl -Value $lines -Encoding ascii

$p = Start-Process gtkwave -ArgumentList @("-S", "`"$tcl`"", "`"$Vcd`"", "`"$Save`"") -PassThru
for ($i = 0; $i -lt 50 -and $p.MainWindowHandle -eq 0; $i++) {
    Start-Sleep -Milliseconds 200
    $p.Refresh()
}
$h = $p.MainWindowHandle
[void][Win]::ShowWindow($h, 3)  # maximize
Start-Sleep -Seconds $Wait

$r = New-Object Win+RECT
[void][Win]::GetWindowRect($h, [ref]$r)
$bmp = New-Object System.Drawing.Bitmap ($r.Right - $r.Left), ($r.Bottom - $r.Top)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$dc = $g.GetHdc()
[void][Win]::PrintWindow($h, $dc, 2)
$g.ReleaseHdc($dc)
$g.Dispose()
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()

Stop-Process -Id $p.Id -Force
Remove-Item $tcl -ErrorAction SilentlyContinue
Write-Output "saved $Out"
