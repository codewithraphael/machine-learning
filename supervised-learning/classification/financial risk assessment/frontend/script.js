const form = document.querySelector("#riskForm");
const result = document.querySelector("#result");
const API_URL = "http://127.0.0.1:8000/predict";
const numericFields = [
  "age",
  "income",
  "credit_score",
  "loan_amount",
  "years_at_current_job",
  "debt_to_income_ratio",
  "assets_value",
  "number_of_dependents",
  "previous_defaults",
  "marital_status_change",
];
const submitButton = form.querySelector('button[type="submit"]');

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
  const payload = { ...values };
  for (const field of numericFields) {
    payload[field] = Number(values[field]);
  }

  submitButton.disabled = true;
  result.textContent = "Assessing risk…";
  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) {
      const detail = typeof body.detail === "string" ? body.detail : "Request failed";
      throw new Error(detail);
    }
    if (typeof body.risk_level !== "string" || typeof body["financial risk probability"] !== "number") {
      throw new Error("The API returned an unexpected response.");
    }

    const probability = (body["financial risk probability"] * 100).toFixed(2);
    result.textContent = `Risk Assessment: ${body.risk_level} · Probability: ${probability}%`;
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unexpected error";
    result.textContent = `Error: ${message}. Check that the API is running.`;
  } finally {
    submitButton.disabled = false;
  }
});