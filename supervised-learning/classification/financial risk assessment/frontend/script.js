const form = document.querySelector("#riskForm");
const result = document.querySelector("#result");
const API_URL = "http://127.0.0.1:8000/predict";

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
    for (const key of ["age", "gender", "education_level", "marital_status", "income", "credit_score", "loan_amount", "loan_purpose", "employment_status", "year_at_current_job", "payment_history", "death_to_income_ratio", "assets_value", "number_of_dependents", "city", "state", "country", "previous_defaults", "marital_status_change"]) {
      if (!values[key]) {
        alert(`Please fill in the ${key.replace(/_/g, " ")} field.`);
        return;
      }
    }

    result.textContent = "Assessing risk…";
    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(values)
        });
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || "Request failed");
        result.textContent = `Risk Assessment: ${body.risk_assessment} · Model ${body.model_version}. ${body.disclaimer}`;
    }
    catch (error) {
        result.textContent = `Error: ${error.message}. Check that the API is running.`;
    }
});