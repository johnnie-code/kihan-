//+------------------------------------------------------------------+
//|                                              ExpertAdvisor.mq5   |
//+------------------------------------------------------------------+
void OnTick() {
    double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
    double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
    Print("Current Ask: ", ask, " | Bid: ", bid);
}
