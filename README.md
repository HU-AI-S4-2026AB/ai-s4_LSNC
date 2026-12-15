# ai-s4_LSNC

## Kernen tellen: mappen

```
kernen_tellen/output/<vergroting>/
├── 1_cellpose/        <- wat Cellpose vond (.npy) + instellingen.csv, niet aankomen
├── 2_nog_nakijken/    <- foto's die je nog moet nakijken (.tif + _seg.npy)
├── 3_nagekeken/       <- door jou nagekeken: klaar, en trainingsdata voor fine-tune
└── telling.csv        <- aantal kernen per foto + status
```

Workflow:

1. `1_labelen.ipynb`: Cellpose labelt de foto's en zet ze in `2_nog_nakijken`.
2. `2_corrigeren.ipynb`: run de cel "Volgende foto". Het Cellpose-programma opent de volgende foto. Sla op (Cmd/Ctrl+S) en sluit het venster. De foto gaat dan naar `3_nagekeken`.
3. `fine_tune/fine_tune.ipynb`: traint direct op alle mappen `3_nagekeken`. Je hoeft niets te kopiëren.
