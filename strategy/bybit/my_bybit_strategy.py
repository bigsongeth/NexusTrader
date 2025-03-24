from decimal import Decimal

from nexustrader.constants import settings
from nexustrader.config import Config, PublicConnectorConfig, PrivateConnectorConfig, BasicConfig
from nexustrader.strategy import Strategy
from nexustrader.constants import ExchangeType, OrderSide, OrderType, KlineInterval
from nexustrader.exchange.bybit import BybitAccountType
from nexustrader.schema import BookL1, Order, Kline
from nexustrader.engine import Engine
from nexustrader.core.log import SpdLog

# 初始化日志
SpdLog.initialize(level="DEBUG", std_level="ERROR", production_mode=True)

# Bybit API凭证
BYBIT_API_KEY = settings.BYBIT.ACCOUNT1.API_KEY
BYBIT_SECRET = settings.BYBIT.ACCOUNT1.SECRET

# 交易参数
SYMBOL = "BTCUSDT-PERP.BYBIT"
TRADE_AMOUNT = Decimal("0.001")  # 交易数量，根据需要调整


class MyBybitStrategy(Strategy):
    def __init__(self):
        super().__init__()
        # 初始化策略状态和参数
        self.position = Decimal("0")
        self.last_price = None
        self.ready_to_trade = False
        self.trade_count = 0
        self.max_trades = 2  # 最大交易次数（测试用）
        
    def on_start(self):
        """策略启动时执行"""
        # 订阅市场数据
        self.subscribe_bookl1(symbols=[SYMBOL])
        self.subscribe_kline(symbols=[SYMBOL], intervals=[KlineInterval.MINUTE_1])
        print(f"策略已启动，正在监控 {SYMBOL}")
        
    def on_bookl1(self, bookl1: BookL1):
        """处理L1订单簿数据"""
        self.last_price = bookl1.ask_price_1
        
    def on_kline(self, kline: Kline):
        """处理K线数据"""
        # 如果是已完成的K线
        if kline.is_closed:
            print(f"收到新的K线: 开盘={kline.open}, 最高={kline.high}, 最低={kline.low}, 收盘={kline.close}")
            self.ready_to_trade = True
            self.trading_logic(kline)
    
    def trading_logic(self, kline: Kline):
        """实现您的交易逻辑"""
        # 示例: 当价格上涨时买入，下跌时卖出 (仅作演示，不是有效的交易策略)
        if not self.ready_to_trade or self.trade_count >= self.max_trades:
            return
            
        if kline.close > kline.open and self.position <= Decimal("0"):
            # 上涨趋势，买入
            self.create_market_buy()
            self.trade_count += 1
        elif kline.close < kline.open and self.position > Decimal("0"):
            # 下跌趋势，卖出
            self.create_market_sell()
            self.trade_count += 1
    
    def create_market_buy(self):
        """创建市价买单"""
        print(f"创建市价买单: {SYMBOL}, 数量: {TRADE_AMOUNT}")
        self.create_order(
            symbol=SYMBOL,
            side=OrderSide.BUY,
            type=OrderType.MARKET,
            amount=TRADE_AMOUNT,
        )
    
    def create_market_sell(self):
        """创建市价卖单"""
        print(f"创建市价卖单: {SYMBOL}, 数量: {TRADE_AMOUNT}")
        self.create_order(
            symbol=SYMBOL,
            side=OrderSide.SELL,
            type=OrderType.MARKET,
            amount=TRADE_AMOUNT,
        )
    
    # 订单回调处理函数
    def on_pending_order(self, order: Order):
        print(f"订单已提交: {order.order_id}")
    
    def on_accepted_order(self, order: Order):
        print(f"订单已接受: {order.order_id}")
    
    def on_filled_order(self, order: Order):
        print(f"订单已成交: {order.order_id}, 成交价: {order.avg_price}, 成交量: {order.filled_amount}")
        # 更新仓位
        if order.side == OrderSide.BUY:
            self.position += order.filled_amount
        else:
            self.position -= order.filled_amount
        print(f"当前仓位: {self.position}")
    
    def on_failed_order(self, order: Order):
        print(f"订单失败: {order.order_id}, 原因: {order.error_msg}")


# 策略配置
config = Config(
    strategy_id="my_bybit_strategy",
    user_id="user_test",
    strategy=MyBybitStrategy(),
    basic_config={
        ExchangeType.BYBIT: BasicConfig(
            api_key=BYBIT_API_KEY,
            secret=BYBIT_SECRET,
            testnet=True,  # 使用测试网
        )
    },
    public_conn_config={
        ExchangeType.BYBIT: [
            PublicConnectorConfig(
                account_type=BybitAccountType.LINEAR_TESTNET,
            )
        ]
    },
    private_conn_config={
        ExchangeType.BYBIT: [
            PrivateConnectorConfig(
                account_type=BybitAccountType.UNIFIED_TESTNET,
            )
        ]
    }
)

# 初始化引擎
engine = Engine(config)

if __name__ == "__main__":
    try:
        engine.start()
    finally:
        engine.dispose() 