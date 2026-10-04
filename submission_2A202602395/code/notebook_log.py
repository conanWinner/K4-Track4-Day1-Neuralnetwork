"""Ghi lại stdout/stderr thật của notebook chạy trên Kaggle vào bản nộp."""
from pathlib import Path
import json
import sys


class Tee:
    def __init__(self, original, buffer):
        self.original, self.buffer = original, buffer
    def write(self, text):
        self.buffer.append(text)
        return self.original.write(text)
    def flush(self):
        return self.original.flush()
    def __getattr__(self, name):
        return getattr(self.original, name)


def install_notebook_recording(path):
    try:
        from IPython import get_ipython
    except ImportError:
        # CLI tạo lại sản phẩm không cần cài IPython.
        return
    ip = get_ipython()
    if ip is None:
        return
    path = Path(path)
    document = json.loads(path.read_text())
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    state = {}
    def before(info=None):
        state.update(stdout=[], stderr=[], original_out=sys.stdout, original_err=sys.stderr)
        sys.stdout = Tee(sys.stdout, state["stdout"])
        sys.stderr = Tee(sys.stderr, state["stderr"])
    def after(result):
        if not state:
            return
        sys.stdout, sys.stderr = state["original_out"], state["original_err"]
        raw = result.info.raw_cell.strip()
        matches = [c for c in document["cells"] if c["cell_type"] == "code"
                   and "".join(c["source"]).strip() == raw]
        if len(matches) != 1:
            print("Không tìm được ô tương ứng để lưu output notebook")
            return
        cell = matches[0]
        cell["execution_count"] = result.execution_count
        cell["outputs"] = [dict(output_type="stream",name=key,text="".join(state[key]))
                           for key in ("stdout","stderr") if state[key]]
        if "p1_overfit20.png" in raw:
            import base64
            figure = path.parent.parent / "figures/p1_overfit20.png"
            if figure.exists():
                cell["outputs"].append(dict(output_type="display_data", metadata={},
                    data={"image/png": base64.b64encode(figure.read_bytes()).decode("ascii")}))
        error = result.error_in_exec or result.error_before_exec
        if error:
            cell["outputs"].append(dict(output_type="error",ename=type(error).__name__,
                                        evalue=str(error),traceback=[str(error)]))
        path.write_text(json.dumps(document,ensure_ascii=False,indent=1)+"\n")
        if "# Đóng gói bản nộp sau khi các số đo đã được lưu" in raw and not error:
            from delivery import package_submission
            package_submission(path.parent.parent)
    ip.events.register("pre_run_cell", before)
    ip.events.register("post_run_cell", after)
    before()
