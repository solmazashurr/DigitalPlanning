<p align="center"><img src="assets/knowwhy-logo.png" alt="KnowWhy" width="360"></p>

<p align="center"><b>Know why. Decide right.</b> · <i>Səbəbi bil, itkini dayandır.</i></p>

# KnowWhy

**Zavodun səhər iclası üçün qərar dəstəyi.** Sənaye 4.0 Hakatonu, 5-ci çağırış: *“Göstəricinin niyə pisləşdiyini gec anlamaq”.*
Komanda: **Solmaz Ashirova**

## Nə edir?

Hər səhər KnowWhy istehsal həcmi, dayanma və itki göstəricilərinə baxır və üç suala cavab verir:

1. **Nə baş verdi?** Hər xətt son 7 günün normasıyla müqayisə olunur (median + MAD), planlı dəyişikliklər çıxarılır, səhv daxil edilmiş rəqəmlər ayrıca göstərilir.
2. **Mümkün səbəb?** Dörd şöbə agenti (Texniki xidmət, Təchizat, Keyfiyyət, Növbə) yalnız öz şöbəsinin məlumatına baxır və sübut gətirir. Hakim sübutları tutuşdurur, ballı səbəb siyahısı verir.
3. **Nəyi yoxlamaq lazımdır?** Ardıcıl yoxlama siyahısı, itki manatla, erkən xəbərdarlıqlar (eyni hissə 3 gündə 2 dəfə qeyd olunubsa).

Son qərarı insan verir; sistem hər cavabın arxasındakı sübutu göstərir.

## Süni intellekt: hibrid və lokal

| Rejim | Harada işləyir | Nə vaxt |
|---|---|---|
| **Lokal model (Ollama)**, məs. `qwen2.5:7b-instruct` | Zavodun öz serverində, məlumat çölə çıxmır | Əsas rejim |
| **Claude API** | Bulud | Lokal server olmayanda, demo |
| **Qayda əsaslı** | Heç bir model lazım deyil | Model əlçatmaz olanda avtomatik ehtiyat |

Tənzimlənən parametrlər (yan paneldə): **temperature** (tövsiyə 0–0.2), **top-p**, **top-k**, maksimum token, gündəlik token büdcəsi. İstifadə olunan tokenlər və (Claude üçün) xərc hər hesabatda göstərilir. Büdcə bitəndə sistem dayanmır, qayda əsaslı rejimə keçir.

Etibar üçün: agentlər yalnız öz alətlərinə çıxış alır, LLM-in dediyi hər rəqəm mənbə ilə yoxlanılır (grounding), son bal deterministik qaydayla hesablanır, hakim onu süni şəkildə qaldıra bilməz. Bu yanaşma **ISO/IEC 42001** prinsiplərinə əsaslanır (izlənə bilən sübut, insan nəzarəti, məhdud çıxış, istifadə jurnalı); sertifikat iddiası deyil.

## Necə işə salmaq

```bash
pip install -r requirements.txt
streamlit run app.py            # brauzerdə http://localhost:8501
```

Lokal model üçün (istəyə görə):

```bash
# https://ollama.com quraşdırın, sonra:
ollama pull qwen2.5:7b-instruct
ollama serve
```

Claude üçün: `export ANTHROPIC_API_KEY=...`

Testlər: `python test_llm_mock.py` · Brauzer demosu: `web/index.html`

## Fayllar

| Fayl | Nədir |
|---|---|
| `core.py` | Deterministik mühərrik: aşkarlama, alətlər, səbəb xəritəsi, ballar, hesabat |
| `llm_agents.py` | Hibrid LLM agentləri (Ollama / Claude), parametrlər, token büdcəsi |
| `app.py` | Streamlit interfeysi |
| `generate_data.py` | Sintetik zavod məlumatı (5 Excel, 6 ssenari) |
| `data/` | Nümunə məlumat: KPI, dayanma jurnalı, xammal, keyfiyyət, növbə |
| `web/` | Brauzer demosu |
| `docs/KnowWhy.pptx` | Təqdimat |
| `assets/` | Loqo |

> Məlumatlar sintetikdir (real zavodun şablonuna uyğun qurulub). Pilotda zavodun öz Excel/1C ixracı ilə işləyir.

---

## English

**KnowWhy** is decision support for a plant's morning meeting. It flags KPI drops (output, downtime, loss), runs four department agents that each see only their own data, and a judge that ranks causes with a deterministic, evidence-based score. It answers *What happened? Likely cause? What to check?* AI runs locally via Ollama (data stays on-prem) or via Claude API, with temperature / top-p / top-k, max tokens and a daily token budget configurable; falls back to rules if no model is available. Designed along ISO/IEC 42001 principles.

Run: `pip install -r requirements.txt && streamlit run app.py`
