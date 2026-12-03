"""The checker must accept objBottom and report the body-clearance row."""
from leap.checker import check


def _scene():
    return {
        'bowlX': [-100, -90], 'bowlY': [-220, -210], 'bowlZ': [30, 35],
        'bowlW': [40, 45], 'bowlM': [90, 110], 'mu': [450, 550],
        'plateX': [0, 10], 'plateY': [250, 260], 'plateZ': [150, 155],
        'tableZ': [0, 1], 'rimR': [70, 80], 'rimD': [50, 60],
        'floorZ': [0, 1], 'objWx': [40, 50], 'objWy': [30, 40],
        'objYaw': [0, 5], 'objBottom': [10, 12],
    }


def _plan(lift):
    return {'graspX': -95, 'graspY': -215, 'graspZ': 10, 'liftZ': lift,
            'placeX': 5, 'placeY': 255, 'placeZ': 200,
            'offX': 0, 'offY': 0, 'offZ': 0,
            'graspYaw': 0, 'graspPitch': 0, 'approachAz': 0}


def test_body_clearance_row_is_reported():
    admitted, rows = check(_scene(), _plan(260))
    assert 'transport_body_clearance' in rows
    assert rows['transport_body_clearance'] >= 0, rows


def test_low_lift_fails_body_clearance():
    admitted, rows = check(_scene(), _plan(158))
    assert rows['transport_body_clearance'] < 0, rows
