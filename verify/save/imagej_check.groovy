// Opens the exported TIFFs with ImageJ's own reader, with no windows, and compares what it
// reports with expect_export.json. See README.md for how to run it.
import groovy.json.JsonSlurper
import ij.io.Opener

def dir = args[0]
// With a second argument: open that series and print a few pixels, to compare with tifffile.
if (args.length > 1) {
    def f = new File(args[1])
    def imp = new Opener().openTiff(f.parent + File.separator, f.name)
    def c = imp.getCalibration()
    println "series: ${imp.getWidth()}x${imp.getHeight()}, ${imp.getStackSize()} images, ${imp.getNFrames()} frames, ${imp.getBitDepth()} bit, pixel ${c.pixelWidth} ${c.getUnit()}"
    for (frame in [1, 2, 38, 64]) {
        def ip = imp.getStack().getProcessor(frame)
        println "pixel frame=${frame - 1} x=123 y=456: ${ip.getf(123, 456)}"
    }
    System.exit(0)
}
def doc = new JsonSlurper().parse(new File(dir, "expect_export.json"))
int bad = 0
int total = 0
def check = { String what, boolean ok, String detail ->
    total++
    if (!ok) { bad++; println "FAIL ${what}: ${detail}" }
}
def near = { double a, double b -> Math.abs(a - b) <= 1e-6 * Math.max(Math.abs(b), 1e-12) }

println "file\tbits\tsize\tframes\tunit\tpixel w\tpixel h\txOrigin\tyOrigin\tinterval\ttime unit\tvalue calibration"
for (e in doc.tiffs) {
    def imp = new Opener().openTiff(dir + File.separator, e.file as String)
    if (imp == null) { check("opens", false, e.file as String); continue }
    def c = imp.getCalibration()
    int n = e.shape.size()
    int frames = n == 3 ? e.shape[0] : 1
    def units = e.units as String
    double factor = units in ["Å", "A"] ? 0.1 : 1.0
    def wantUnit = [(("µm")): "µm", "Å": "nm", "A": "nm", "": "pixel"].getOrDefault(units, units)
    boolean uncalibrated = units == ""

    check("image size", imp.getWidth() == e.shape[n - 1] && imp.getHeight() == e.shape[n - 2], e.file as String)
    check("frame count", imp.getStackSize() == frames && imp.getNFrames() == frames,
          "${e.file}: stack ${imp.getStackSize()}, frames ${imp.getNFrames()}")
    check("bit depth", imp.getBitDepth() == ((e.depth as String) == "Float32" ? 32 : 16), e.file as String)
    def gotUnit = c.getUnit()
    check("unit", gotUnit == wantUnit || (wantUnit == "µm" && gotUnit in ["um", "µm", "µm"]),
          "${e.file}: ${gotUnit} vs ${wantUnit}")
    if (!uncalibrated) {
        check("pixel width", near(c.pixelWidth, (e.scale_x as double) * factor), "${e.file}: ${c.pixelWidth}")
        check("pixel height", near(c.pixelHeight, (e.scale_y as double) * factor), "${e.file}: ${c.pixelHeight}")
    }
    if ((e.offset_x as double) != 0)
        check("x origin", near(c.xOrigin, -(e.offset_x as double) / (e.scale_x as double)), "${e.file}: ${c.xOrigin}")
    if ((e.offset_y as double) != 0)
        check("y origin", near(c.yOrigin, -(e.offset_y as double) / (e.scale_y as double)), "${e.file}: ${c.yOrigin}")
    if (frames > 1) {
        check("frame interval", near(c.frameInterval, e.frame_scale as double), "${e.file}: ${c.frameInterval}")
        check("time unit", c.getTimeUnit() == e.frame_units, "${e.file}: ${c.getTimeUnit()}")
    }
    def d = (e.depth as String)
    String cal = "-"
    if (d.contains("Auto") || d.contains("Range")) {
        check("value calibration present", c.calibrated(), "${e.file}: function ${c.getFunction()}")
        def co = c.getCoefficients()
        if (co != null) cal = "${co[0]} + ${co[1]} x (${c.getValueUnit()})"
    }
    println "${e.file}\t${imp.getBitDepth()}\t${imp.getWidth()}x${imp.getHeight()}\t${imp.getNFrames()}\t${gotUnit}\t${c.pixelWidth}\t${c.pixelHeight}\t${c.xOrigin}\t${c.yOrigin}\t${c.frameInterval}\t${c.getTimeUnit()}\t${cal}"
    imp.close()
}
println "ImageJ checks: ${total - bad} of ${total} pass"
System.exit(bad == 0 ? 0 : 1)
