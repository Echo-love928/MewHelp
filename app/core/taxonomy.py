"""The order of this table defines the classifier's output columns."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    name: str
    boundary: str
    examples: tuple[str, ...]
    severity: str = "宽"


TOPICS = (
    Topic("退换货", "退货、换货、退款怎么办，修归保修维修，退归这里",
          ("退货", "退款", "退钱", "想退了", "七天无理由还能退不"), "严"),
    Topic("物流", "货走到哪了、什么时候送到，运费的钱事归运费",
          ("快递", "发货", "到哪了", "怎么还不动", "海外直邮"), "严"),
    Topic("尺码", "大小、码数合不合适", ("猫窝买大了", "猫别墅尺寸", "项圈偏码", "适合几斤的猫"), "严"),
    Topic("发票", "开票、抬头、报销凭证",
          ("开发票", "发票抬头开错了", "能开增值税发票吗", "合并开票"), "严"),
    Topic("质量问题", "商品本身的毛病", ("开胶", "破了个洞", "有瑕疵", "猫砂盆电机坏了"), "严"),
    Topic("运费", "运费谁出、运费险理赔，管的是钱，货走到哪了归物流",
          ("包邮吗", "退货运费谁承担", "运费险怎么赔"), "中"),
    Topic("优惠活动", "券和活动怎么用、能不能叠", ("优惠券", "满减", "活动价", "能叠加用吗", "双十一有活动吗"), "中"),
    Topic("价保", "买完降价了补不补差价", ("刚买就降价了", "能补差价吗", "保价期多久"), "中"),
    Topic("支付", "付款环节出的问题", ("付不了款", "花呗分期", "扣了两次钱", "货到付款", "数字人民币"), "中"),
    Topic("订单修改", "下单之后改信息、取消订单", ("改地址", "改电话号码", "订单还能取消吗"), "中"),
    Topic("库存补货", "有没有货、什么时候补", ("有货吗", "断货了", "什么时候补货", "有现货吗"), "中"),
    Topic("商品信息", "材质、功能、用法", ("什么材质", "怎么洗", "冻干怎么保存", "废砂盒多久倒", "猫粮怎么选"), "中"),
    Topic("保修维修", "保修期限、维修换新，修归这里，退归退换货", ("保修多久", "坏了能修吗", "能换新吗"), "中"),
    Topic("账号", "登录、绑定、账号安全", ("登录不上", "忘了密码", "换绑手机号", "注销账号")),
    Topic("会员积分", "会员权益、积分怎么用", ("积分怎么用", "会员几级", "积分能抵钱吗")),
    Topic("评价", "评价、晒单的规则", ("评价怎么改", "追评在哪写", "晒单有奖励吗")),
    Topic("其他", "上面都对不上的，先兜底", ("闲聊", "转人工", "客服几点上班")),
)
TOPIC_CLASSES = tuple(topic.name for topic in TOPICS)
LABEL2ID = {name: index for index, name in enumerate(TOPIC_CLASSES)}
ID2LABEL = dict(enumerate(TOPIC_CLASSES))
RED_LINES = {"严": 0.9, "中": 0.8, "宽": None}


def terminology_table() -> str:
    return "\n".join(
        f"{topic.name}：{topic.boundary}。例：{'、'.join(topic.examples)}"
        for topic in TOPICS
    )
