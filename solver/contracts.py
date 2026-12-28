"""Structural answer checks; these do not establish recognition accuracy."""
import math


POINT_TYPES = {1005, 1006, 1007, 1008, 1015, 1016, 1017, 1018, 1019, 1021, 1022, 1023, 1026}
SLIDE_TYPES = {1004, 1010, 1011, 1012, 1020}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    if isinstance(value, dict):
        xy = (value.get('x'), value.get('y'))
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        xy = value[:2]
    else:
        return None
    return tuple(xy) if all(_finite(n) for n in xy) else None


def result_problem(type_code, data, params=None):
    params = params or {}
    if not isinstance(data, dict) or not data:
        return '识别结果为空或格式错误'
    if type_code in (1001, 1002, 1003, 1027):
        return None if isinstance(data.get('text'), str) and data['text'].strip() else '识别文字为空'
    if type_code in SLIDE_TYPES:
        key = 'total_distance' if type_code == 1011 else 'distance'
        return None if _finite(data.get(key)) and data[key] >= 0 else '滑动距离缺失或无效'
    if type_code == 1009:
        return None if _finite(data.get('angle')) else '旋转角度缺失或无效'
    if type_code in POINT_TYPES:
        points = data.get('points')
        if not isinstance(points, list):
            return '点位列表缺失'
        if type_code == 1021 and data.get('pass_through') is True and points == [] and data.get('count', 0) == 0:
            return None
        if 'count' in data and (type(data['count']) is not int or data['count'] != len(points)):
            return '点位数量与count不一致'
        if not points:
            cells = data.get('cells')
            if params.get('target') and data.get('engine') == 'vlm_grid' and isinstance(cells, list) and cells and all(
                    isinstance(cell, dict) and cell.get('has') is False for cell in cells):
                return None
            return '未识别到目标点位'
        coords = [_point(point) for point in points]
        if None in coords:
            return '点位坐标无效'
        if len(set(coords)) != len(coords):
            return '目标点位重复'
        expected = None
        for key in ('words', 'icons', 'phrase', 'pos'):
            if params.get(key):
                expected = len(params[key])
                break
        if expected is None and data.get('total') is not None:
            expected = data['total']
        if expected is None and type_code == 1016 and not params.get('target'):
            expected = params.get('count', 3)
        if expected is not None and len(points) != expected:
            return f'目标点位不足或多余: expected={expected}, actual={len(points)}'
    if type_code == 1014:
        swap = data.get('swap')
        if not isinstance(swap, (list, tuple)) or len(swap) != 2:
            return '交换目标缺失'
    if type_code == 1024:
        path = data.get('path')
        if not _finite(data.get('moveX')) and not (isinstance(path, list) and len(path) >= 2):
            return '曲线位移或描边路径缺失'
    if type_code == 1025:
        path = data.get('path')
        if not isinstance(path, list) or len(path) < 2 or any(_point(p) is None for p in path):
            return '轨迹路径缺失或无效'
    return None
