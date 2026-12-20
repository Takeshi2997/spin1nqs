make check                                   # まず A・D（N=4, ℓc=5）で動作確認
make NS="4 6 8" KMAXS=6 RATIOS="0.0 0.1 0.2 0.3 0.4 0.6 1.0" -j2
make summary                                 # → results/u3.0_L…/summary.csv
make LPERN=1.5707963267948966 NS="4 6 8"     # 密度一定（L = N·π/2）の系列
make OPTS="k1=false savegs=true" RATIOS="0.10 0.12 0.14 …" && make fidelity
make OPTS="channel=true wsym=true"           # 重い診断量も出す

cd results/u8.0_L6.283185307179586
awk 'FNR==1 && NR!=1 {next} {print}' N*_k*_r*.csv > summary_all.csv