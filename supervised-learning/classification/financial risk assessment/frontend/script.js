const form = document.querySelector("#riskForm");
const result = document.querySelector("#result");
const API_URL = "http://localhost:8000/predict";

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
    for (const key of ["age", "gender", "education_level", "marital_status", "income", "credit_score", "loan_amount", "loan_purpose", "employment_status", "year_at_current_job", "payment_history", "death_to_income_ratio", "assets_value", "number_of_dependents", "city", "country", "previous_defaults", "marital_status_change"]) {
      if (!values[key]) {
        alert(`Please fill in the ${key.replace(/_/g, " ")} field.`);
        return;
      }
    }
});