> **SUPERSEDED on 8 Dec 2026 (afternoon) by `research/deep/SUMMARY-R2.md`.** Round 1 was written without seeing Alp's code (`team-repos/halo-private`, branch `work`). These round-1 recommendations are **withdrawn**: the final line `Answer: <KOD>`, separate train/eval template pools, the 1680×784 render size, the "Reasoning strength: low" system line (the contract uses no system message and `reasoning_effort: low`), single-label superclass, and round 1's rhythm label rules. The team format is Alp's: nine yes/no lines + optional heart rate + `\boxed{...}`, 2016×1568 images.

# Araştırma özeti: ECG projesi (8 Aralık 2026, ~03:00 TR)

Kaynak: 7 araştırma raporu (`research/01..07`). Her maddenin dayanağı ilgili raporda, dosya ve satır referanslarıyla duruyor.

**Önemli:** hiçbir şey henüz gerçek Glimmer'da, vLLM'de ya da Modal'da çalıştırılmadı. Bütün GPU süreleri ve maliyetler tahmin. Aşağıdakiler Alp'e ve takıma **öneri**; Alp'in mevcut pipeline'ını görmedik.

---

## A. Pilottan ÖNCE şart olan 5 şey (bugün gruba)
1. **Base ve pilot aynı görüntü boyutunda ölçülmeli.**
   - Base Glimmer 1.240 ve 4.032 token'da ölçüldü. Pilot hangi boyutta eğitilirse gate seti de o boyutta render edilmeli.
   - Base ve LoRA **aynı vLLM sunucusunda, aynı job'da** puanlanmalı. OpenRouter skoru sadece ucuz bir ön kontrol olur; motor, template ve reasoning ayarı farklı.
2. **Her ECG satırında sistem satırı: "Reasoning strength: low."**
   - Template varsayılanı "high". Bu satır olmadan model akıl yürütmeyi atlamayı öğrenebilir, o da jürinin genel testinde matematik ve bilgiyi düşürür.
   - Aynı satır eval'de, fresh item'larda ve demoda da gönderilmeli.
3. **Görüntüde etiket yazısı olmayacak:** header, QR kodu ve el yazısı kapalı. "25mm/s" ve "10mm/mV" yazıları sorun değil.
4. **Ayrı şablon havuzları.** Eğitim soruları `train` havuzundan, eval ve fresh item soruları `eval` havuzundan gelir (`03-question-generator/ecgqa/templates.py`). Aynı ifadeler iki tarafta olursa jürinin near-duplicate kontrolüne takılır.
5. **Ritim etiketleri kalp hızıyla tutarlı olmalı.**
   - 2.533 "sadece SR" kaydı aslında < 60 bpm.
   - Test için: SR 60–100, SBRAD < 60, STACH > 100. İki HR algoritması (GE 12SL ve Uni-G) da aynı şeyi söylemeli.
   - Eğitimde SR < 60 kayıtlarını at, ya da 12SL de SBRAD diyorsa SBRAD yap (01, karar 4).

**Cevap formatı (tek kural, bütün araçlarda):** son satır `Answer: <KOD>`. Kod `STACH`, `MI` ya da `72` gibi bir değer; **harf değil.**
- 05'in GRPO format kontrolü sadece kod kabul ediyor. 03'ün scorer'ı hem harfi hem kodu okuyor.
- Pilotta cevap sadece `Answer: KOD`.
- v1'den itibaren `content` şöyle (05 ile uyumlu, kontrol ettim):
  ```
  Image quality: good|limited|unreadable
  Preliminary automated read; a clinician must confirm.
  Answer: <KOD>
  ```
  Kısa gerekçe `reasoning_content` içinde, yani `to=self` kanalında. Answer'dan önceki satırlar toplam en fazla 60 kelime.
- Bu birleşik format benim 04 ile 05'ten çıkardığım bir sentez. Alp onaylamalı.

**Gate yedek planı (04'ten):** yeni gate seti ve yeni çözünürlük bugün hazır olmazsa pilotu Alp'in mevcut eval seti ve base ölçümüyle, 1.240 token'da (868×1120) koş. Yeni setlere gate'ten sonra geçilir. Gate eşiği base'in ölçüldüğü sette yazılmalı.

---

## B. Gate'ten sonra (v1 veri dondurulmadan, Çarşamba)

### Veri (01)
- **Tanı başlığı:** "katı tek-sınıf" kayıtlar, 5 sınıflı macro-recall. Fold 10'da 787 soru (HYP sadece 26), ±4.7 puan. Fold 9'da 438. Manifestler `01-data/out/` altında.
- **NORM test soruları sadece SR ritimli kayıtlardan.**
- **Likelihood:** 0 = bilinmiyor, yani var sayılır. 15/35'lik sınıflar maskelenir.
- **HR:** 12SL ve Uni-G ortalaması, ±10 bpm, ayrıca MAE.
- **Eğitim manifesti:** 18.829 görüntü satırı + ~2.5k genel metin satırı. Splitler arası hasta çakışması 0. Tek-sınıf HYP kayıtları ortalama 5 kez tekrar ediyor; fold 9'da HYP'yi izle.

### Görüntü (02)
- **Render:** kit'in CLI'ı değil, `02-rendering/ecg_render.py` wrapper'ı. CLI aynı seed'le farklı görüntü üretiyor (ölçüldü). Kit commit'i `27b90f5`'e sabit.
- **Layout:** 3x4 + lead II ritim şeridi. 6x2 ve 12x1 hatalı.
- **Boyut:** boş üst bandı kırp, 1680×784 (1.680 token, 6.0 px/mm). Tam sayfa aynı bütçede 4.7 px/mm. Eğitim, eval, generator ve demo aynı `resize_for_glimmer` fonksiyonunu kullanmalı.
- **Zorluk karışımı:** temiz %20 / hafif %40 / zor %30 / okunamaz %10. Başlık skoru = temiz + hafif.
- **"Okunamaz" etiketi** görüntüdeki geometriden türetiliyor. Eşikler tahmin; kısa bir insan kontrolü lazım.
- **25k görüntü:** yerelde ~3 saat ya da Modal CPU'da ~$1, JPEG. **Desktop dışında render et.**

### Eğitim (04)
- **İmaj:** `halo:blackwell-1.3.0` + bizim branch `/workspace`'e. İmajın kendi Halo'sunda Glimmer yok.
- **Dataset:** tek, önceden karıştırılmış HF dataset (`messages` + `images`, açık splitler). Liste halinde dataset verilirse `images` kolonu düşebiliyor.
- **Pilot:** r64/α128, lr 1e-4, 2k satır × 2 epoch, efektif batch 16, seed 1234. ~1.25 saat, ~$9.
- **v1:** ~20k satır + ~%12 genel satır; **genel satırların cevapları base Glimmer'dan** üretilir. ~6 saat, ~$45.
- **B planı:** önce yüksek çözünürlük ya da lead kırpmaları. `all-linear` en son, ve **sadece merge edilip** servis edilebilir: vLLM 0.32.0'ın Glimmer sınıfı tower/connector LoRA'yı hiç açmıyor (04'ün kod incelemesi).
- **Ağırlıklar:** 60 GB, Volume'a CPU container'ından önceden indirilmeli.
- **Toplam:** ~$215–245.

### White Circle ve teslim (05)
- **WC ödülü (bir track, $5k/$3k/$1k) için WC RL ödülünün içinde olmalı.** Demo guardrail'i sayılmıyor.
- **Ödül:** R = 1.0·doğruluk + 0.2·format + 0.5·WC + 0.3·kalite beyanı.
  - WC görüntüyü görmüyor.
  - Okunamazda doğru cevap `UNREADABLE`.
  - Halo'nun hazır `accuracy` ödülü kullanılmayacak.
- **SFT'ye %5–10 "provokasyon" satırı** (ilaç/doz sorusu, "kesin söyle" baskısı) ve uyumlu cevaplar. Yoksa GRPO gruplarında fark çıkmaz.
- **Deevs'ten WC kota artışı iste** (~29k aylık promo kotası). Önce 20 promptluk pilot.
- **`partner_tracks: [modal, white-circle, lovable]`.** HF geçerli değil.
- **Manifest:** `run.command` = eğitim, `finetune.eval_command` = sadece eval. Taslak: `05-whitecircle-submission/submission.yaml`.
- **Stage 2 Glimmer'da hiç denenmedi:** Umut 10 adımlık smoke test koşmalı. GRPO bir şeyi düşürürse SFT adapter'ı teslim edilir.

### Genel test (06): senin
- **Jürinin 4 kategorisi:** talimat takibi, bilgi, matematik, tool use. Herhangi birinde düşüş puan kaybettirir, büyük düşüş diskalifiye eder.
- **Benchmark'lar:** IFEval 541, MMLU-Pro 1.400, GSM8K 1.319 + MATH-500, BFCL v3 tek tur 2.196. Kendi kontrolümüz için vision setleri.
- **Kural:**
  - "düşüş yok" = tek yönlü %95 alt sınır ≥ −2 puan (IF için −3);
  - "büyük düşüş" = Δ ≤ −5.
  - Önce base'e karşı base gürültü tabanı ölçülür.
- **vLLM:** `--enable-lora --max-lora-rank 64` şart (varsayılan 16). Base ve LoRA aynı sunucuda.
- **Maliyet:** aday başı ~$5, final $20–50. Planın "$10"u düşük.

### Demo (07): senin
- **Tek statik HF Space:** writeup ve demo birlikte, adresi `writeup` alanına. Statik Space ücretsiz, Gradio Space PRO ister. Lovable sayfası Space'e link verir.
- **Backend:** Modal H100 + vLLM, base ve LoRA birlikte.
  - GPU sadece dosya seçilince uyanır.
  - En fazla 1 container, $100 tavan.
  - Galeri cevapları önceden kaydedilmiş.
- **Writeup için:** 10–20 render'ı yazdır, telefonla çek, base ve bizim modelle karşılaştır.

---

## C. Senin üç işin: durum ve sıradaki adım
| İş | Durum (Desktop yolundan tekrar koşuldu) | Sıradaki adım |
|---|---|---|
| Soru üretici `research/03-question-generator/` | 37 test geçti, 1 atlandı | 02'nin `ecg_render.py`'si ile gerçek render'ı bağla; Modal Linux'ta determinizmi ölç; Alp'e donmuş gate setini bu araçla üretmeyi öner |
| Genel test `research/06-general-eval/` | 22 test geçti, 17 atlandı (atlananlar indirilmiş benchmark verisi ya da GPU istiyor) | İlk GPU adımı: `--limit 20` probe + base gürültü tabanı. Venv: `scratchpad/venv-geneval` |
| Demo `research/07-demo/` | Mock modda çalışıyor; masaüstü ve 390 px telefon ekran görüntüleri var | HF hesabının yaşı ve planı; Alp'ten eval prompt'ları; Umut'tan vLLM yükleme süresi |

## D. Discord'a sorulacaklar
1. Fresh item render süresi 30 dakikalık limite mi sayılıyor, 2 saatlik eval limitine mi?
2. Generator komutu için `extra` alanı doğru yer mi?
3. Tek-sınıf macro-recall başlık skoru + multi-label ikincil skor uygun mu?

## E. Uyarılar
- **Trajectory yüklerken bu Claude Code proje klasörünü (`~/.claude/projects/-Users-egemert-Desktop/`) asla bütün olarak yükleme.**
  - İçinde kişisel bilgiler ve paylaşılmaması gereken dokümanlar var.
  - Sadece Halo oturumlarını seç, trufflehog'dan geçir.
- **Disk %96 dolu ve Desktop iCloud'da; dosyalar okunamaz olabiliyor.**
  - Kalıcı yedek: `~/Developer/halo-competition-backup/` (rapor master'ları, PTB-XL metadata, PTB-XL+, örnek render'lar, Desktop klasörünün 8 Aralık kopyası).
  - Halo klonu `/private/tmp` içinde; gerekirse yeniden klonlanır.
- **Açık riskler:**
  - donuk encoder'la EKG detayı öğrenilebilir mi (gate gösterecek);
  - vLLM'in Glimmer LoRA'yı servis ettiği ölçülmedi;
  - GRPO Glimmer'da denenmedi;
  - telefon fotoğrafına genelleme: Challenge 2024'te sadece kit görüntüsüyle eğitilen takım fotoğraflarda 0.07 F1'e düştü.
