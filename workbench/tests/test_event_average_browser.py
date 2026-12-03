import json

from test_browser_cdp import _reader_wait, reader_cdp

from brainlens.review_annotations import create_review_annotation
from brainlens.storage import WorkbenchStore


def test_reload_labels_clears_local_average_after_external_edit(tmp_path, reader_cdp):
    cdp = reader_cdp
    external_store = WorkbenchStore(tmp_path / "ws")
    panel = "document.querySelector('#eventAverageHost')"
    selected_label = f"{panel}.querySelectorAll('select')[1]?.selectedOptions[0]?.textContent"

    def add_marker(onset):
        create_review_annotation(external_store, "CaseA", "CaseA", onset=onset, trial_type="Stimulus")

    def click_button(caption):
        _reader_wait(cdp, f"""(() => {{
            const button = [...{panel}.querySelectorAll('button')]
                .find(el => el.textContent === {json.dumps(caption)} && !el.disabled);
            if (!button) return false;
            button.click();
            return true;
        }})()""")

    def wait_for_plot(count):
        _reader_wait(cdp, f"""{panel}.querySelector('svg polyline') &&
                              {panel}.innerText.includes('N={count}/{count}')""")

    add_marker(3.0)
    cdp.eval(f"{panel}.querySelector('summary').click()")
    _reader_wait(cdp, f"Boolean({panel}.querySelector('select'))")
    cdp.eval(f"""(() => {{
        const origin = {panel}.querySelector('select');
        origin.value = 'local';
        origin.dispatchEvent(new Event('change', {{bubbles: true}}));
    }})()""")
    click_button("Reload labels")
    _reader_wait(cdp, f"{selected_label} === 'Stimulus (1)'")
    click_button("Compute")
    wait_for_plot(1)

    # A second writer changes the recording's annotations while this Reader stays open.
    add_marker(8.0)
    click_button("Reload labels")
    _reader_wait(cdp, f"{selected_label} === 'Stimulus (2)'")
    assert not cdp.eval(f"Boolean({panel}.querySelector('svg'))")
    assert not cdp.eval(f"{panel}.innerText.includes('N=1/1')")

    click_button("Compute")
    wait_for_plot(2)
