from random import Random


def logistics_state(tracking_no: str) -> tuple[str, str]:
    rng = Random(f"logistics:{tracking_no}")
    code = rng.choice(("PICKED_UP", "IN_TRANSIT", "DELIVERING", "DELIVERED"))
    city = rng.choice(("深圳", "广州", "杭州", "上海", "成都"))
    return code, city
