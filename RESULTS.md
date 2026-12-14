# Experiment results (dev set, Recall@20 / Precision@20, full-catalog ranking)

Each script appends one row per finished experiment. Band hit rate = hit rate of label movies grouped by global popularity rank. "Paper metric" = hits / min(20, n).

| Time | Method | Parameters | Recall@20 | Prec@20 | Hit rate 101-500 | 501-2000 | 2001+ | Distinct movies recommended | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 10-26 20:17 | Popularity | top100 | 0.1472 | 0.0796 |  |  |  |  | official baseline |
| 10-26 20:17 | Item-KNN | cosine, all neighbors, pow=1 | 0.2566 | 0.1272 |  |  |  |  | first run |
| 10-26 20:17 | EASE | lam=300 | 0.3551 | 0.1804 | 0.2754 | 0.0769 | 0.0094 | 2305 | baseline, with band statistics |
| 10-26 20:17 | EASE + popularity discount | lam=300, score/pop^0.1 | 0.3569 | 0.1809 | 0.2804 | 0.1057 | 0.0216 | 2884 | post-processing |
| 10-26 20:17 | EASE + popularity discount | lam=300, score/pop^0.2 | 0.3515 | 0.1768 | 0.2764 | 0.1337 | 0.0420 | 3693 | post-processing |
| 10-26 20:17 | EASE + popularity discount | lam=300, score/pop^0.3 | 0.3385 | 0.1666 | 0.2580 | 0.1564 | 0.0706 | 4910 | post-processing |
| 10-26 20:17 | EASE + popularity discount | lam=300, score/pop^0.5 | 0.2621 | 0.1170 | 0.1705 | 0.1486 | 0.1197 | 13685 | post-processing |
| 10-26 20:17 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=100, a=0.05 | 0.3543 | 0.1792 | 0.2709 | 0.0800 | 0.0134 | 2550 | 47s |
| 10-26 20:18 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=100, a=0.2 | 0.3554 | 0.1804 | 0.2694 | 0.0768 | 0.0129 | 2514 | 66s |
| 10-26 20:18 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=100, a=0.5 | 0.3553 | 0.1806 | 0.2642 | 0.0719 | 0.0115 | 2473 | 85s |
| 10-26 20:18 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=300, a=0.2 | 0.3561 | 0.1813 | 0.2718 | 0.0733 | 0.0091 | 2291 | 105s |
| 10-26 20:19 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=300, a=1.0 | 0.3520 | 0.1794 | 0.2563 | 0.0615 | 0.0073 | 2168 | 124s |
| 10-26 20:19 | EASE popularity-weighted regularization | reg_j=lam+a*pop_j, lam=50, a=1.0 | 0.3518 | 0.1791 | 0.2547 | 0.0646 | 0.0111 | 2459 | 143s |
| 11-08 17:26 | EASE | lam=300 (recomputed) | 0.3551 | 0.1804 | 0.2754 | 0.0769 | 0.0094 | 2305 | experiment 2 baseline |
| 11-08 17:26 | EASE + time constraint | lam=300, filter release year > rating year+0 | 0.3560 | 0.1806 | 0.2759 | 0.0770 | 0.0095 | 2307 | filtered 32.62%  of (user, movie) pairs |
| 11-08 17:27 | EASE + time constraint | lam=300, filter release year > rating year+1 | 0.3555 | 0.1805 | 0.2756 | 0.0769 | 0.0095 | 2305 | filtered 29.95%  of (user, movie) pairs |
| 11-08 17:27 | EASE + time constraint | lam=300, filter release year > rating year+2 | 0.3552 | 0.1804 | 0.2755 | 0.0769 | 0.0094 | 2304 | filtered 27.36%  of (user, movie) pairs |
| 11-08 17:27 | EASE + per-band popularity discount | lam=300, 6 bands α∈[-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4], 2-fold cross-fitting, with time constraint m=0 | 0.3560 | 0.1810 | 0.2796 | 0.0967 | 0.0184 | 2902 | each band's α chosen on the other half of users |
| 11-08 17:45 | Mult-VAE | smoke: hid=600 lat=200 drop=0.5 beta=0.2 anneal=40ep lr=0.001 wd=0.0 bs=500, best ep 5/5, val=0.3138 | 0.3337 | 0.1603 | 0.2314 | 0.0830 | 0.0220 | 3137 | 62s, seed 0 |
| 11-08 18:08 | Mult-VAE | vae_base: hid=600 lat=200 drop=0.5 beta=0.2 anneal=40ep lr=0.001 wd=0.0 bs=500, best ep 50/100, val=0.3385 | 0.3575 | 0.1717 | 0.2431 | 0.0922 | 0.0219 | 3722 | 1370s, seed 0 |
| 11-08 18:24 | EASE (blend table reference) | z-score blend, w_vae=0.0, vae=vae_base | 0.3551 | 0.1804 | 0.2754 | 0.0769 | 0.0094 | 2305 | paper metric 0.3947 |
| 11-08 18:24 | EASE+VAE blend | z-score blend, w_vae=0.5, vae=vae_base | 0.3574 | 0.1812 | 0.2766 | 0.0778 | 0.0096 | 2311 | paper metric 0.3971 |
| 11-08 18:24 | EASE+VAE blend | z-score blend, w_vae=0.8, vae=vae_base | 0.3605 | 0.1825 | 0.2788 | 0.0787 | 0.0096 | 2335 | paper metric 0.4005 |
| 11-08 18:24 | VAE (blend table reference) | z-score blend, w_vae=1.0, vae=vae_base | 0.3573 | 0.1716 | 0.2431 | 0.0921 | 0.0218 | 3717 | paper metric 0.3918 |
| 11-23 21:11 | Mult-VAE | paper: hid=600 lat=200 drop=0.5 beta=0.2 anneal=164ep lr=0.001 wd=0.0 bs=500, best ep 110/200, val=0.3425 | 0.3626 | 0.1739 | 0.2530 | 0.0835 | 0.0168 | 3239 | 2412s, seed 0 |
| 11-23 21:55 | RecVAE | recvae: hid=600 lat=200 gamma=0.005 drop=0.5 lr=0.0005 enc/dec=3/1 bs=500, best outer ep 34/50, val=0.3570 | 0.3784 | 0.1849 | 0.2631 | 0.0983 | 0.0277 | 3846 | paper metric 0.4172; 2320s, seed 0 |
| 11-23 17:19 | recvae+edlae_l300_p0.2 blend | norm=top-z w_recvae=0.8 (chosen on 5k val users, val=0.3615) | 0.3828 | 0.1888 | 0.2732 | 0.0936 | 0.0226 | 3385 | paper metric 0.4229; vs EASE-300 +0.0276 [+0.0247, +0.0305] |
| 11-23 18:38 | RecVAE | recvae_s1: hid=600 lat=200 gamma=0.005 drop=0.5 lr=0.0005 enc/dec=3/1 bs=500, best outer ep 45/50, val=0.3583 | 0.3784 | 0.1843 | 0.2647 | 0.0968 | 0.0246 | 3703 | paper metric 0.4167; 2479s, seed 1 |
| 11-30 18:02 | recvae+edlae_l300_p0.2 per-bucket blend | top-z; w per history bucket 0.85/0.80/0.70/0.35/0.50 (val 0.3628) | 0.3831 | 0.1901 | 0.2803 | 0.0883 | 0.0162 | 3141 | paper metric 0.4240; vs EASE-300 +0.0279 [+0.0249, +0.0307] |
| 11-30 18:05 | LightGBM reranker(blend top-100) | lambdarank, 25 feats, 114 rounds, trained on 5k val users | 0.3891 | 0.1926 | 0.2979 | 0.1045 | 0.0265 | 3497 | paper metric 0.4303; vs blend +0.0063 [+0.0043, +0.0085]; vs EASE-300 +0.0340 [+0.0311, +0.0369] |
| 11-30 18:13 | LightGBM reranker(blend top-100) + time features | lambdarank, 39 feats, 71 rounds, trained on 5k val users | 0.3891 | 0.1925 | 0.2939 | 0.1055 | 0.0260 | 3486 | paper metric 0.4302; vs blend +0.0063 [+0.0043, +0.0084]; vs EASE-300 +0.0339 [+0.0311, +0.0369] |
| 12-03 02:00 | RecVAE | recvae_s3: hid=600 lat=200 gamma=0.005 drop=0.5 lr=0.0005 enc/dec=3/1 bs=500, best outer ep 29/50, val=0.3584 | 0.3779 | 0.1844 | 0.2636 | 0.0970 | 0.0258 | 3806 | paper metric 0.4165; 2541s, seed 3 (Colab L4) |
| 12-03 03:53 | RecVAE | recvae_s4: hid=600 lat=200 gamma=0.005 drop=0.5 lr=0.0005 enc/dec=3/1 bs=500, best outer ep 34/50, val=0.3580 | 0.3798 | 0.1849 | 0.2626 | 0.0989 | 0.0257 | 3788 | paper metric 0.4185; 2549s, seed 4 (Colab L4); snapshot average (last 10 epochs) val 0.3570 dev 0.3817 paper metric 0.4207 |
