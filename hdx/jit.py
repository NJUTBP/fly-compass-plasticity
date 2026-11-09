"""numba 可选：有 numba 时编译；未安装或编译失败时退回纯 Python（结果相同，只是慢很多）。

环境变量：
    HDX_NO_NUMBA=1      强制纯 Python（调试用）
    HDX_NUMBA_CACHE=0   关闭 numba 磁盘缓存（路径含特殊字符导致缓存失败时使用）
"""
import os
import warnings

try:
    if os.environ.get("HDX_NO_NUMBA", "") not in ("", "0"):
        raise ImportError("disabled by HDX_NO_NUMBA")
    import numba
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    numba = None
    HAVE_NUMBA = False

CACHE = os.environ.get("HDX_NUMBA_CACHE", "1") not in ("0", "")


def jit(func):
    """编译入口函数。第一次调用时编译；带缓存编译失败先改为不缓存重试，仍失败则警告并改用纯 Python。"""
    if not HAVE_NUMBA:
        return func
    holder = {"f": numba.njit(cache=CACHE)(func), "mode": "try", "retried": not CACHE}

    def wrapper(*args):
        if holder["mode"] == "jit":
            return holder["f"](*args)
        if holder["mode"] == "py":
            return func(*args)
        try:
            result = holder["f"](*args)
        except Exception as exc:  # noqa: BLE001
            if not holder["retried"]:
                holder["retried"] = True
                try:
                    holder["f"] = numba.njit(cache=False)(func)
                    result = holder["f"](*args)
                    holder["mode"] = "jit"
                    warnings.warn(f"numba 缓存不可用，{func.__name__} 已改为不缓存编译：{exc!r}")
                    return result
                except Exception as exc2:  # noqa: BLE001
                    exc = exc2
            holder["mode"] = "py"
            warnings.warn(f"numba 编译 {func.__name__} 失败，改用纯 Python（会慢很多）：{exc!r}")
            return func(*args)
        holder["mode"] = "jit"
        return result

    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    wrapper.py_func = func
    return wrapper
