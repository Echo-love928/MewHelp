from random import Random

from mcp_servers.mock_logistics import logistics_state


def order_snapshot(order_id: str) -> dict:
    """与订单选择器共用的稳定演示数据。"""
    rng = Random(f"order:{order_id}")
    status = rng.choice(["待付款", "已付款", "已发货", "已签收"])
    tracking_no = None
    if order_id == "1001" or status in {"已发货", "已签收"}:
        tracking_no = f"SF{Random(f'tracking:{order_id}').randrange(10**12):012d}"
        shipping_status, _ = logistics_state(tracking_no)
        status = "已签收" if shipping_status == "DELIVERED" else "已发货"
    return {
        "order_id": order_id,
        "status": status,
        "amount": rng.randint(50, 2000),
        "created_at": f"2026-07-{rng.randint(1, 12):02d} 10:00",
        "product": rng.choice(["智能猫砂盆", "猫粮 5kg", "猫爬架", "自动饮水机"]),
        "tracking_no": tracking_no,
    }


def list_user_orders(user_id: str) -> list[dict]:
    rng = Random(f"user_orders:{user_id}")
    order_ids = rng.sample(range(1000, 10000), rng.randint(2, 4))
    fields = ("order_id", "product", "status", "amount")
    orders = (order_snapshot(str(order_id)) for order_id in order_ids)
    return [{key: order[key] for key in fields} for order in orders]
