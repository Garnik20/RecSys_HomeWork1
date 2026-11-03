import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback


def main():
    directory = Path(__file__).resolve().parent
    os.chdir(directory)
    sys.path.insert(0, str(directory))
    path = directory / 'experiments.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    notebook['metadata']['language_info']['version'] = sys.version.split()[0]
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    scope = {'__name__': '__main__'}
    current_outputs = []

    def display(*objects):
        for obj in objects:
            data = {'text/plain': repr(obj)}
            if hasattr(obj, '_repr_html_'):
                html = obj._repr_html_()
                if html is not None:
                    data['text/html'] = html
            current_outputs.append({'output_type': 'display_data', 'data': data, 'metadata': {}})

    scope['display'] = display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def show(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            buffer = io.BytesIO()
            figure.savefig(buffer, format='png', dpi=130, bbox_inches='tight')
            current_outputs.append({'output_type': 'display_data', 'metadata': {},
                                    'data': {'image/png': base64.b64encode(buffer.getvalue()).decode('ascii'),
                                             'text/plain': f'Figure {number}'}})
        plt.close('all')

    plt.show = show
    execution = 0
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        execution += 1
        current_outputs = []
        cell['execution_count'] = execution
        output = io.StringIO()
        print(f'Executing cell {execution} (notebook index {index})', flush=True)
        started = time.perf_counter()
        failed = None
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                exec(compile(''.join(cell['source']), f'experiments.ipynb:cell{execution}', 'exec'), scope)
            except Exception as error:
                failed = error
                current_outputs.append({'output_type': 'error', 'ename': type(error).__name__,
                                        'evalue': str(error), 'traceback': traceback.format_exc().splitlines()})
        text = output.getvalue()
        cell['outputs'] = ([{'output_type': 'stream', 'name': 'stdout', 'text': text}] if text else []) + current_outputs
        temporary = path.with_suffix('.ipynb.tmp')
        temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
        temporary.replace(path)
        print(text, end='', flush=True)
        print(f'Cell {execution}: {time.perf_counter() - started:.1f}s', flush=True)
        if failed:
            raise RuntimeError(f'Notebook execution failed in cell {execution}') from failed
    print(f'Executed and saved {path}', flush=True)


if __name__ == '__main__':
    main()
