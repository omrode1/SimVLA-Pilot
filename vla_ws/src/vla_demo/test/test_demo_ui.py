"""Unit tests for the Flask demo UI endpoints and overlay helper."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', 'vla_simulation')))

demo_ui = pytest.importorskip('vla_demo.demo_ui_node')
DemoState = demo_ui.DemoState
create_app = demo_ui.create_app
draw_detection_overlays = demo_ui.draw_detection_overlays


class FakeBridge:
    """In-memory mock replacing DemoBridgeNode for Flask endpoint tests."""

    def __init__(self):
        self.commands = []
        self.spawns = []
        self.removes = []
        self.resets = 0

    def send_command(self, cmd):
        self.commands.append(cmd)

    def send_spawn(self, shape, color, position=None):
        self.spawns.append({'shape': shape, 'color': color, 'position': position})

    def send_remove(self, label):
        self.removes.append(label)

    def send_reset(self):
        self.resets += 1


@pytest.fixture()
def client_and_mocks():
    state = DemoState(shapes=['cube', 'cylinder'], colors=['orange', 'purple', 'cyan'])
    bridge = FakeBridge()
    app = create_app(state, bridge)
    app.config['TESTING'] = True
    return app.test_client(), state, bridge


def test_index_returns_html(client_and_mocks):
    client, _, _ = client_and_mocks
    resp = client.get('/')
    assert resp.status_code == 200
    assert b'SimVLA-Pilot' in resp.data
    assert b'/video_feed' in resp.data


def test_api_state_reflects_updates(client_and_mocks):
    client, state, _ = client_and_mocks
    state.set_image(np.zeros((480, 640, 3), dtype=np.uint8))
    state.set_detections({'red_cube': {'pixel': [100, 120], 'position': [0.5, -0.2, 0.05]}})
    state.set_objects({'red_cube': {'shape': 'box', 'color_rgb': [1, 0, 0], 'static': False}})
    state.add_response({'status': 'done', 'message': 'Finished.', 'command': 'move red'})
    state.add_event({'ok': True, 'message': 'Spawned', 'label': 'orange_cylinder'})

    resp = client.get('/api/state')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['has_image'] is True
    assert 'red_cube' in data['detections']
    assert 'red_cube' in data['objects']
    assert data['responses'][-1]['status'] == 'done'
    assert data['events'][-1]['label'] == 'orange_cylinder'
    assert data['catalog']['shapes'] == ['cube', 'cylinder']
    assert data['catalog']['colors'] == ['orange', 'purple', 'cyan']


def test_api_command_validation_and_publish(client_and_mocks):
    client, _, bridge = client_and_mocks
    assert client.post('/api/command', json={'command': '   '}).status_code == 400
    assert bridge.commands == []

    resp = client.post('/api/command', json={'command': 'put red cube on platform'})
    assert resp.status_code == 200
    assert bridge.commands == ['put red cube on platform']


def test_api_spawn_validation_and_publish(client_and_mocks):
    client, _, bridge = client_and_mocks
    assert client.post('/api/spawn', json={'shape': 'cube'}).status_code == 400
    assert client.post(
        '/api/spawn', json={'shape': 'cube', 'color': 'orange', 'position': [1]}
    ).status_code == 400
    assert client.post(
        '/api/spawn', json={'shape': 'cube', 'color': 'orange', 'position': ['a', 'b']}
    ).status_code == 400

    assert client.post(
        '/api/spawn', json={'shape': 'cylinder', 'color': 'orange'}
    ).status_code == 200
    assert client.post(
        '/api/spawn', json={'shape': 'cube', 'color': 'cyan', 'position': [0.5, -0.1]}
    ).status_code == 200
    assert bridge.spawns == [
        {'shape': 'cylinder', 'color': 'orange', 'position': None},
        {'shape': 'cube', 'color': 'cyan', 'position': [0.5, -0.1]},
    ]


def test_api_remove_and_reset(client_and_mocks):
    client, _, bridge = client_and_mocks
    assert client.post('/api/remove', json={}).status_code == 400
    assert client.post('/api/remove', json={'label': 'orange_cylinder'}).status_code == 200
    assert bridge.removes == ['orange_cylinder']

    assert client.post('/api/reset', json={}).status_code == 200
    assert bridge.resets == 1


def test_draw_detection_overlays_modifies_copy():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_detection_overlays(
        frame,
        {'orange_cylinder': {'pixel': [200, 220], 'position': [0.45, -0.15, 0.05]}},
        {'orange_cylinder': {'color_rgb': [1.0, 0.45, 0.0]}},
        {'status': 'executing', 'message': 'Moving orange cylinder'},
    )
    assert out.shape == frame.shape
    assert not np.any(frame)
    assert np.any(out)


def test_render_annotated_jpeg_placeholder_and_live():
    state = DemoState(shapes=['cube'], colors=['orange'])
    jpg_placeholder = state.render_annotated_jpeg()
    assert jpg_placeholder.startswith(b'\xff\xd8')
    state.set_image(np.full((480, 640, 3), 64, dtype=np.uint8))
    jpg_live = state.render_annotated_jpeg()
    assert jpg_live.startswith(b'\xff\xd8')


def test_free_label_y_avoids_existing_labels():
    from vla_demo.demo_ui_node import _boxes_overlap, _free_label_y
    placed = [(98, 86, 204, 102)]
    y = _free_label_y(placed, 100, 100, 100, 10, 480)
    box = (98, y - 14, 204, y + 2)
    assert not _boxes_overlap(box, placed[0])
    assert _free_label_y([], 100, 100, 100, 10, 480) == 100
