import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

class Trade:
    def __init__(self, id, entry_price, sl_price, tp_price):
        self.id = id
        self.entry_price = entry_price
        self.sl_price = sl_price
        self.tp_price = tp_price
        self.status = "OPEN"
        self.profit_locked = False

def simulate():
    logging.info("=========================================")
    logging.info("🚀 SIMULATION: Trailing SL & Pyramiding")
    logging.info("=========================================\n")
    
    price = 2500.00
    atr = 2.0
    
    open_trades = []
    trade_counter = 1
    
    # 1. First setup
    logging.info(f"--- TIME T=1: Price is ${price:.2f} ---")
    logging.info("Setup 1 Triggered (Confidence 65%)")
    t1 = Trade(trade_counter, price, price - (2*atr), price + (10*atr))
    open_trades.append(t1)
    logging.info(f"   [+] Opened BUY Trade #{t1.id} @ {t1.entry_price:.2f} | SL: {t1.sl_price:.2f}")
    trade_counter += 1
    
    # 2. Price flows up
    price = 2505.00
    logging.info(f"\n--- TIME T=2: Price surges to ${price:.2f} ---")
    
    for t in open_trades:
        if t.status == "OPEN":
            profit = price - t.entry_price
            if profit >= (1.5 * atr) and not t.profit_locked:
                new_sl = t.entry_price + (0.5 * atr)
                t.sl_price = new_sl
                t.profit_locked = True
                logging.info(f"   [!] Trade #{t.id} Reached +1.5 ATR Profit! Moving SL to Break-Even+ (${new_sl:.2f})")
    
    # 3. Second setup (Pyramiding)
    logging.info("\n--- TIME T=3: Price continues, another setup triggers ---")
    price = 2506.00
    logging.info("Setup 2 Triggered (Confidence 55%)")
    logging.info("   (Pyramiding Allowed: Adding to winning position!)")
    t2 = Trade(trade_counter, price, price - (2*atr), price + (10*atr))
    open_trades.append(t2)
    logging.info(f"   [+] Opened BUY Trade #{t2.id} @ {t2.entry_price:.2f} | SL: {t2.sl_price:.2f}")
    
    # 4. Trailing both trades
    price = 2515.00
    logging.info(f"\n--- TIME T=4: Massive surge to ${price:.2f} ---")
    for t in open_trades:
        if t.status == "OPEN":
            # Trailing SL at Current Price - 2 ATR
            trail_sl = price - (2 * atr)
            if trail_sl > t.sl_price:
                logging.info(f"   [^] Trailing SL for Trade #{t.id} moved from {t.sl_price:.2f} to {trail_sl:.2f}")
                t.sl_price = trail_sl
                
    # 5. Price reverses and hits SL
    price = 2510.00
    logging.info(f"\n--- TIME T=5: Price retraces to ${price:.2f} ---")
    for t in open_trades:
        if t.status == "OPEN" and price <= t.sl_price:
            t.status = "CLOSED"
            pnl = t.sl_price - t.entry_price
            logging.info(f"   [x] Trade #{t.id} Hit Trailing SL @ {t.sl_price:.2f}. Locked Profit: +${pnl:.2f}/unit")

simulate()
