# Robustnost payoff matice

Spouštějte z kořene projektu, například:

```bash
python -m src.perturbation_analysis.pipeline --top-k 3 --limit 1 --n-perturbations 20 --n-restarts 10
python -m src.perturbation_analysis.pipeline --top-k 2 --lemma ancient --error-rate 0.031 --output output/perturbation_analysis_half_noise
```

Stejná selekce jako stávající OED experiment: přesně `top_k` významů,
alespoň 10 pozorování, průměrný podíl alespoň 0.001 a normalizace po letech.
`--dev-data-size` odřízne poslední body před perturbací a fitováním.
Každý běh vytváří jednu celou perturbovanou trénovací trajektorii a teprve
poté ji fituje pomocí více restartů. Restarty nejsou nezávislé perturbace.
Baseline se nově fituje na původním tréninku za stejných podmínek.
Používá se původní residuals_function_v2 včetně L2 a LSODA; pro více než
3 významy se stejně jako v původním fitu používá L2=0.05.
Inicializace optimalizovaného y0 používá logaritmy podílů, protože residual
převádí parametry softmaxem. Starý fitter předává přímo podíly, proto
baseline nemusí přesně odpovídat historickým uloženým výsledkům.

## Model šumu

Výchozí error_rate=0.062 vychází pouze z uživatelem uvedené přesnosti
identifikace 93.8 %. Není to odhad směrodatné odchylky ani kalibrovaný model
chyb OED. Pro každý zdrojový význam a čas se přenese náhodný podíl
U(0, 2*error_rate) jeho hmoty do ostatních významů s Dirichlet(1) vahami.
Přenosy jsou nezávislé mezi časy a zdroji; podíly zůstávají nezáporné a mají
součet jedna. Nejde o opravu chybných anotací, ale o citlivostní scénář
s průměrnou přenesenou hmotou 6.2 %. Přenosy se mohou navzájem kompenzovat.
Chyby mezi vybranými významy jsou zjednodušení: chybí záměny s vyřazenými
významy, počty tokenů, confusion matrix i časová korelace chyb.
Doporučené porovnání scénářů: 0, 0.031, 0.062 a 0.124, každý do jiné složky.
Nulový šum kontroluje variabilitu samotné optimalizace.

## Výstup

Jeden JSON na lemma v `output/perturbation_analysis/data`, čitelný existujícím
json_loader.load_lemmas. Původní pole A, observed, years, names, senses,
proportions a meta jsou doplněna o baseline, perturbations a uncertainty.
Každá perturbace obsahuje A, y0, skutečné train_rmse, optimalizační cost,
trajektorii, identifikaci RNG a diagnostiku restartů. Hodnoty nejsou zaokrouhlené.
Seed je deterministický pro lemma a nezávisí na pořadí zpracování.
Opakovaný běh do stejné složky přepíše výsledky odpovídajících lemmat.
Ukládání je atomické po dokončení lemmatu.

Agregace ukládá průměr, medián, výběrovou směrodatnou odchylku a empirické
kvantily koeficientů. To jsou intervaly citlivosti za zvoleného šumu,
ne kalibrované intervaly spolehlivosti skutečné hodnoty A.
Wilsonovy intervaly se počítají pro četnosti znamének a shodu znaménka
s baseline, podmíněně na konvergovaných fitech. Znaménko nula znamená
abs(A) <= zero_threshold. Fixovaná diagonála není testována na stabilitu.
Počty selhání a Wilsonův interval úspěšnosti jsou uloženy zvlášť; neúspěšné
fity nevstupují do agregace. Fit bez konvergence všech restartů je selhání,
nikoli nulová matice. Pokud selže baseline, A je null a shoda s ní se nepočítá.
Existující analýzy vyžadující číselné A musí takové záznamy odfiltrovat.

Wilsonův interval je interval pro binomický podíl:
https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm
Jednotlivé intervaly nejsou současné intervaly pro celou matici.
20 perturbací je pilotní nastavení; kvantily a četnosti budou hrubé.
Při zero_diagonal=False nelze absolutní koeficienty replikátorové matice
jednoznačně identifikovat: přičtení stejného řádku ke všem řádkům nemění
dynamiku. Výchozí fixovaná nulová diagonála tuto invarianci odstraňuje.

## Vizualizace uloženého experimentu

```python
from src.perturbation_analysis import perturbation_results
figures = perturbation_results.load_and_visualize_perturbation_results(
    "output/pertubation_analysis_half_nois/data", lemma="ability",
    save_dir="output/pertubation_analysis_half_nois/visualizations",
)
```

Alternativně `python -m src.perturbation_analysis.perturbation_results PATH --lemma ability
--save-dir output/figures --no-show` (argumenty na jednom řádku).
PATH může být jeden JSON nebo adresář JSONů. Modul nic znovu nefituje.
Vrací slovník lemma → trojice matplotlib figures (compound, signs, fit_errors).
První okno kombinuje všechny trajektorie na společných osách s maticí vpravo,
ve stylu replicator_plotter.pretty_plot_compound: barvy C0, C1, …, značky
významů, legenda s definicemi, osy time/frequency a červeno-bílo-zelená matice.
Matice obsahuje medián, empirické kvantily a baseline; fixovaná diagonála
je označená. Další graf ukazuje četnosti všech tří znamének s jednotlivými
Wilsonovými intervaly. Jejich konce se nemusí sčítat na jedna.
Trajektorie používají společně uložené A a y0 každého úspěšného běhu,
nikoli nezávislé kombinování mezí koeficientů. Zobrazuje se bodové pásmo
empirických kvantilů, jednotlivé křivky, baseline a původní pozorování.
Histogram přepočítává RMSE všech křivek vůči stejným původním trénovacím
datům; uložené train_rmse perturbací měří chybu vůči jiným, zašuměným datům.
`future_years=200` je výchozí extrapolace na dalších 200 let;
`future_years=0` ji vypne. Budoucí trajektorie jsou čárkované. Část za
tréninkem je označená. Počty selhaných simulací jsou uvedené v grafu.
Pásma jsou podmíněná na úspěšných simulacích a nejsou predikční intervaly.
Nové experimenty ukládají JSON pod názvem lemmatu, například ability.json.
Speciální znaky včetně lomítek se v názvu kódují pomocí URL percent encoding.
Starší soubory s hashovaným názvem lze stále načíst.

### Pilot ability, error_rate=0.031, seed=42

Všech 20/20 perturbací konvergovalo. Oba volné koeficienty byly v každém
běhu záporné (práh nuly 0.0001): odhad četnosti 100 %, jednotlivý 95%
Wilsonův interval [83.89 %, 100 %]. Stejný interval má shoda s baseline
a úspěšnost fitování. Pro nepozorované nulové či kladné znaménko je interval
[0 %, 16.11 %]. Nejde o pravděpodobnost, že skutečný koeficient je záporný;
je to nejistota odhadu četnosti za konkrétního perturbujícího mechanismu.
Intervaly jsou podmíněné na konvergenci a nejsou společnou garancí pro matici.

| Koeficient (pořadí names v JSONu) | Baseline | Medián | 95% empirický rozsah |
| --- | ---: | ---: | ---: |
| A[1,2] | -0.036541 | -0.033984 | [-0.037395, -0.032027] |
| A[2,1] | -0.003852 | -0.003658 | [-0.006844, -0.002152] |

Druhý koeficient má vzhledem ke své velikosti výrazně vyšší variabilitu,
přesto se zde jeho znaménko nemění. Nulová diagonála je fixovaná volbou
modelu. Pro dvouvýznamový replikátor se dvěma zápornými mimodiagonálními
koeficienty je vnitřní rovnováha nestabilní. Podíl prvního významu v této
rovnováze A[1,2]/(A[1,2]+A[2,1]) má v perturbacích medián 0.903 a
95% empirický rozsah [0.845, 0.937]. Baseline začíná na 0.748, pod touto
hranicí; model tedy předpovídá pokles prvního významu. Tato interpretace
se vztahuje k fitovanému modelu a zvolenému šumu.
Baseline RMSE je 0.03620. Úzký rozptyl přefitovaných křivek sám o sobě
neznamená dobré zachycení všech časových změn v původních datech.
20 běhů poskytuje jen hrubé kvantily. I při samých shodách je potřeba
alespoň 73 nezávislých perturbací, aby dolní mez dvoustranného 95%
Wilsonova intervalu překročila 95 %.

Načítání zajišťuje `perturbation_results.load_perturbation_results(path, lemma=None)`.
Vykreslování je samostatně v `src.visualization.perturbation_visualization`,
funkce `visualize_perturbation_results(data, future_years=200)` přijímá již načtený
záznam a vrací trojici figures. `load_and_visualize_perturbation_results`
propojuje tyto kroky, případně uloží obrázky a zavolá show.
