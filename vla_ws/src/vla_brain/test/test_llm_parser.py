"""Unit tests for the keyword-based command parser."""

import pytest

from vla_brain.llm_node import parse_command


@pytest.mark.parametrize('phrase, obj', [
    ('red cube', 'red_cube'),
    ('green cube', 'green_cube'),
    ('yellow cylinder', 'yellow_cylinder'),
])
def test_supported_objects(phrase, obj):
    result = parse_command(f'pick the {phrase} and place it on the blue platform')
    assert result == {'action': 'pick_and_place', 'object': obj, 'target': 'blue_platform'}


def test_case_insensitive():
    result = parse_command('PICK the Red Cube and PLACE it on the BLUE Platform')
    assert result == {
        'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}


@pytest.mark.parametrize('command', [
    'pick the red cube',
    'move the red cube to the blue platform',
    'place it',
    '',
])
def test_missing_verb_is_unknown_action(command):
    assert parse_command(command) == {'action': 'unknown'}


def test_unknown_object():
    result = parse_command('pick the purple sphere and place it on the blue platform')
    assert result == {
        'action': 'pick_and_place', 'object': 'unknown', 'target': 'blue_platform'}


def test_unknown_target():
    result = parse_command('pick the green cube and place it on the red table')
    assert result == {
        'action': 'pick_and_place', 'object': 'green_cube', 'target': 'unknown'}
