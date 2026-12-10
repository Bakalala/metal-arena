# Mojo kernels for metal-arena, exposed to Python as an extension module
# (built by `import mojo.importer; import arena_mojo`).
#
# Design: a `Runner` owns one DeviceContext and a list of fp32 device buffers.
# Python uploads inputs once (outside timing), allocates outputs once, then each
# timed call is one `launch_*` (enqueue only, no sync); `sync()` waits.
# Same arrangement as the TileLang and numba-metal backends.

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from max.gpu import thread_idx, block_idx
from max.gpu.primitives import block
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import exp, log, sqrt

comptime TPB = 256
comptime NWARPS = TPB // 32
comptime F32 = DType.float32


# ---------------------------------------------------------------- kernels

def softmax_k(x: MutPointer[Float32, MutUntrackedOrigin], y: MutPointer[Float32, MutUntrackedOrigin], C: Int32):
    var row = Int(block_idx.x)
    var c = Int(C)
    var o = row * c
    var t = Int(thread_idx.x)
    var m: Float32 = Float32.MIN
    for i in range(t, c, TPB):
        m = max(m, x[unsafe_offset=o + i])
    m = block.max[block_size=TPB](m)
    var s: Float32 = 0.0
    for i in range(t, c, TPB):
        s += exp(x[unsafe_offset=o + i] - m)
    s = block.sum[block_size=TPB](s)
    var inv = 1.0 / s
    for i in range(t, c, TPB):
        y[unsafe_offset=o + i] = exp(x[unsafe_offset=o + i] - m) * inv


def softmax_bwd_k(y: MutPointer[Float32, MutUntrackedOrigin], dy: MutPointer[Float32, MutUntrackedOrigin],
                  dx: MutPointer[Float32, MutUntrackedOrigin], C: Int32):
    var row = Int(block_idx.x)
    var c = Int(C)
    var o = row * c
    var t = Int(thread_idx.x)
    var d: Float32 = 0.0
    for i in range(t, c, TPB):
        d += y[unsafe_offset=o + i] * dy[unsafe_offset=o + i]
    d = block.sum[block_size=TPB](d)
    for i in range(t, c, TPB):
        dx[unsafe_offset=o + i] = y[unsafe_offset=o + i] * (dy[unsafe_offset=o + i] - d)


def cross_entropy_k(logits: MutPointer[Float32, MutUntrackedOrigin], targets: MutPointer[Float32, MutUntrackedOrigin],
                    loss_rows: MutPointer[Float32, MutUntrackedOrigin], grad: MutPointer[Float32, MutUntrackedOrigin],
                    T: Int32, V: Int32):
    # targets are passed as float32 (exact for V < 2^24)
    var row = Int(block_idx.x)
    var v = Int(V)
    var o = row * v
    var t = Int(thread_idx.x)
    var tgt = Int(targets[unsafe_offset=row])
    var m: Float32 = Float32.MIN
    for i in range(t, v, TPB):
        m = max(m, logits[unsafe_offset=o + i])
    m = block.max[block_size=TPB](m)
    var s: Float32 = 0.0
    for i in range(t, v, TPB):
        s += exp(logits[unsafe_offset=o + i] - m)
    s = block.sum[block_size=TPB](s)
    var lse = m + log(s)
    if t == 0:
        loss_rows[unsafe_offset=row] = lse - logits[unsafe_offset=o + tgt]
    var inv_s = 1.0 / s
    var inv_t = 1.0 / Float32(Int(T))
    for i in range(t, v, TPB):
        var p = exp(logits[unsafe_offset=o + i] - m) * inv_s
        if i == tgt:
            p -= 1.0
        grad[unsafe_offset=o + i] = p * inv_t


def adamw_k(p: MutPointer[Float32, MutUntrackedOrigin], g: MutPointer[Float32, MutUntrackedOrigin],
            m: MutPointer[Float32, MutUntrackedOrigin], v: MutPointer[Float32, MutUntrackedOrigin],
            po: MutPointer[Float32, MutUntrackedOrigin], mo: MutPointer[Float32, MutUntrackedOrigin],
            vo: MutPointer[Float32, MutUntrackedOrigin], hp: MutPointer[Float32, MutUntrackedOrigin], N: Int32):
    # hp = [lr, b1, b2, eps, wd, bc1, bc2]
    var i = Int(block_idx.x) * TPB + Int(thread_idx.x)
    if i >= Int(N):
        return
    var lr = hp[unsafe_offset=0]
    var b1 = hp[unsafe_offset=1]
    var b2 = hp[unsafe_offset=2]
    var eps = hp[unsafe_offset=3]
    var wd = hp[unsafe_offset=4]
    var bc1 = hp[unsafe_offset=5]
    var bc2 = hp[unsafe_offset=6]
    var gi = g[unsafe_offset=i]
    var mi = b1 * m[unsafe_offset=i] + (1.0 - b1) * gi
    var vi = b2 * v[unsafe_offset=i] + (1.0 - b2) * gi * gi
    var pi = p[unsafe_offset=i] * (1.0 - lr * wd)
    pi -= lr * (mi / bc1) / (sqrt(vi / bc2) + eps)
    po[unsafe_offset=i] = pi
    mo[unsafe_offset=i] = mi
    vo[unsafe_offset=i] = vi


# ---------------------------------------------------------------- Python type

struct Runner(Movable, Writable):
    var ctx: DeviceContext
    var bufs: List[DeviceBuffer[F32]]

    def __init__(out self) raises:
        self.ctx = DeviceContext()
        self.bufs = List[DeviceBuffer[F32]]()

    def write_to[W: Writer](self, mut writer: W):
        writer.write("Runner(", len(self.bufs), " buffers)")

    def write_repr_to[W: Writer](self, mut writer: W):
        writer.write("Runner(", len(self.bufs), " buffers)")

    @staticmethod
    def py_init(out self: Runner, args: PythonObject, kwargs: PythonObject) raises:
        self = Self()

    @staticmethod
    def device_name(py_self: PythonObject) raises -> PythonObject:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        return PythonObject(self_ptr[].ctx.name())

    @staticmethod
    def alloc(py_self: PythonObject, n: PythonObject) raises -> PythonObject:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var b = self_ptr[].ctx.enqueue_create_buffer[F32](Int(py=n))
        self_ptr[].bufs.append(b)
        return PythonObject(len(self_ptr[].bufs) - 1)

    @staticmethod
    def upload(py_self: PythonObject, host_addr: PythonObject, n: PythonObject) raises -> PythonObject:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        # host_addr: numpy float32 array's .ctypes.data (Python int)
        var count = Int(py=n)
        var src = host_addr.unsafe_get_as_pointer[F32]()
        var b = self_ptr[].ctx.enqueue_create_buffer[F32](count)
        self_ptr[].ctx.enqueue_copy(b, src)
        self_ptr[].ctx.synchronize()
        self_ptr[].bufs.append(b)
        return PythonObject(len(self_ptr[].bufs) - 1)

    @staticmethod
    def download(py_self: PythonObject, idx: PythonObject, host_addr: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var dst = host_addr.unsafe_get_as_pointer[F32]()
        self_ptr[].ctx.enqueue_copy(dst, self_ptr[].bufs[Int(py=idx)])
        self_ptr[].ctx.synchronize()

    @staticmethod
    def sync(py_self: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        self_ptr[].ctx.synchronize()

    @staticmethod
    def free_all(py_self: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        self_ptr[].ctx.synchronize()
        self_ptr[].bufs.clear()

    @staticmethod
    def softmax(py_self: PythonObject, args: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        # args = (x, y, R, C)
        ref r = self_ptr[]
        var x = r.bufs[Int(py=args[0])]
        var y = r.bufs[Int(py=args[1])]
        r.ctx.enqueue_function[softmax_k](x, y, Int32(Int(py=args[3])),
                                                     grid_dim=Int(py=args[2]), block_dim=TPB)

    @staticmethod
    def softmax_bwd(py_self: PythonObject, args: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        # args = (y, dy, dx, R, C)
        ref r = self_ptr[]
        var y = r.bufs[Int(py=args[0])]
        var dy = r.bufs[Int(py=args[1])]
        var dx = r.bufs[Int(py=args[2])]
        r.ctx.enqueue_function[softmax_bwd_k](y, dy, dx, Int32(Int(py=args[4])),
                                                             grid_dim=Int(py=args[3]), block_dim=TPB)

    @staticmethod
    def cross_entropy(py_self: PythonObject, args: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        # args = (logits, targets_f32, loss_rows, grad, T, V)
        ref r = self_ptr[]
        var lg = r.bufs[Int(py=args[0])]
        var tg = r.bufs[Int(py=args[1])]
        var lr = r.bufs[Int(py=args[2])]
        var gr = r.bufs[Int(py=args[3])]
        var T = Int(py=args[4])
        r.ctx.enqueue_function[cross_entropy_k](lg, tg, lr, gr, Int32(T), Int32(Int(py=args[5])),
                                                                 grid_dim=T, block_dim=TPB)

    @staticmethod
    def adamw(py_self: PythonObject, args: PythonObject) raises:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        # args = (p, g, m, v, po, mo, vo, hp, N)
        ref r = self_ptr[]
        var N = Int(py=args[8])
        r.ctx.enqueue_function[adamw_k](
            r.bufs[Int(py=args[0])], r.bufs[Int(py=args[1])],
            r.bufs[Int(py=args[2])], r.bufs[Int(py=args[3])],
            r.bufs[Int(py=args[4])], r.bufs[Int(py=args[5])],
            r.bufs[Int(py=args[6])], r.bufs[Int(py=args[7])], Int32(N),
            grid_dim=(N + TPB - 1) // TPB, block_dim=TPB)


@export
def PyInit_arena_mojo() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("arena_mojo")
        _ = (
            m.add_type[Runner]("Runner")
            .def_py_init[Runner.py_init]()
            .def_method[Runner.device_name]("device_name")
            .def_method[Runner.alloc]("alloc")
            .def_method[Runner.upload]("upload")
            .def_method[Runner.download]("download")
            .def_method[Runner.sync]("sync")
            .def_method[Runner.free_all]("free_all")
            .def_method[Runner.softmax]("softmax")
            .def_method[Runner.softmax_bwd]("softmax_bwd")
            .def_method[Runner.cross_entropy]("cross_entropy")
            .def_method[Runner.adamw]("adamw")
        )
        return m.finalize()
    except e:
        abort(String("error creating arena_mojo module: ", e))
