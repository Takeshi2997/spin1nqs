make check                                   # まず A・D（N=4, ℓc=5）で動作確認
make NS="4 6 8" KMAXS=6 RATIOS="0.0 0.1 0.2 0.3 0.4 0.6 1.0" -j2
make summary                                 # → results/u3.0_L…/summary.csv
make LPERN=1.5707963267948966 NS="4 6 8"     # 密度一定（L = N·π/2）の系列
make OPTS="k1=false savegs=true" RATIOS="0.10 0.12 0.14 …" && make fidelity
make OPTS="channel=true wsym=true"           # 重い診断量も出す

awk -F, 'NR==1{print "N ratio E2 dE/dimer rotor_ratio grhoL2 x_half gap F"; next}
{printf "%d %.2f %.5f %+.4f %7.3f %.4f %.3f %.4f %.3f\n",$1,$4,$13,$18,$22,$24,$25,$16,$29}' summary.csv \
| sort -k1,1n -k2,2n | column -t