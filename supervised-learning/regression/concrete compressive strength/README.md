# Concrete Compressive Strength

---

## Run the web app

Start the API from this project directory so it serves both the frontend and prediction endpoint from the same origin:

```powershell
cd api
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` in your browser. Do not open `frontend/index.html` directly or serve the frontend from a separate static server; `/predict` must reach the FastAPI app.

## Data Type

- Multivariate

## Abstract

Concrete is the most important material in civil engineering. The concrete compressive strength is a highly nonlinear function of age and ingredients. These ingredients include cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, and fine aggregate.

## Sources

- Original Owner and Donor: Prof. I-Cheng Yeh
- Department of Information Management, Chung-Hua University, Hsin Chu, Taiwan 30067, R.O.C.
- e-mail: icyeh@chu.edu.tw
- TEL: 886-3-5186511
- Date Donated: August 3, 2007

## Data Characteristics

- Number of instances (observations): 1030
- Number of attributes: 9
- Attribute breakdown: 8 quantitative input variables, and 1 quantitative output variable
- Missing attribute values: None
- Notes: Data is in raw form (not scaled).

## Variable Information

The concrete compressive strength (MPa) for a given mixture at a specific age (days) was determined from laboratory tests. The order below corresponds to the columns in the dataset.

| Name | Data Type | Measurement | Description |
| --- | --- | --- | --- |
| Cement (component 1) | quantitative | kg in a m3 mixture | Input variable |
| Blast Furnace Slag (component 2) | quantitative | kg in a m3 mixture | Input variable |
| Fly Ash (component 3) | quantitative | kg in a m3 mixture | Input variable |
| Water (component 4) | quantitative | kg in a m3 mixture | Input variable |
| Superplasticizer (component 5) | quantitative | kg in a m3 mixture | Input variable |
| Coarse Aggregate (component 6) | quantitative | kg in a m3 mixture | Input variable |
| Fine Aggregate (component 7) | quantitative | kg in a m3 mixture | Input variable |
| Age | quantitative | Day (1–365) | Input variable |
| Concrete compressive strength | quantitative | MPa | Output variable (target) |

## Summary Statistics

- See original dataset for detailed statistics. The dataset contains raw measurements for inputs and the measured compressive strength in MPa.

## Past Usage and References

1. I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural networks," Cement and Concrete Research, Vol. 28, No. 12, pp. 1797–1808 (1998).
2. I-Cheng Yeh, "Modeling Concrete Strength with Augment-Neuron Networks," Journal of Materials in Civil Engineering, ASCE, Vol. 10, No. 4, pp. 263–268 (1998).
3. I-Cheng Yeh, "Design of High Performance Concrete Mixture Using Neural Networks," Journal of Computing in Civil Engineering, ASCE, Vol. 13, No. 1, pp. 36–42 (1999).
4. I-Cheng Yeh, "Prediction of Strength of Fly Ash and Slag Concrete By The Use of Artificial Neural Networks," Journal of the Chinese Institute of Civil and Hydraulic Engineering, Vol. 15, No. 4, pp. 659–663 (2003).
5. I-Cheng Yeh, "A mix Proportioning Methodology for Fly Ash and Slag Concrete Using Artificial Neural Networks," Chung Hua Journal of Science and Engineering, Vol. 1, No. 1, pp. 77–84 (2003).
6. Yeh, I-Cheng, "Analysis of strength of concrete using design of experiments and neural networks," Journal of Materials in Civil Engineering, ASCE, Vol.18, No.4, pp.597–604 (2006).

## Acknowledgements, Copyright, and Availability

Reuse of this database is unlimited with retention of the copyright notice for Prof. I-Cheng Yeh and the following published paper:

I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural networks," Cement and Concrete Research, Vol. 28, No. 12, pp. 1797–1808 (1998).

---

*Converted from the original README.txt provided with the dataset.*
