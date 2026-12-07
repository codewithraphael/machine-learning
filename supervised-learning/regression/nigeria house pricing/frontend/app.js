const form = document.querySelector("#rent-form");
const result = document.querySelector("#result");
const API_URL = "http://127.0.0.1:8000/api/v1/predict";

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
  for (const key of ["bedrooms", "bathrooms", "area_sqm", "has_parking", "property_age"]) {
    values[key] = Number(values[key]);
  }
  result.textContent = "Estimating…";
  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values)
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || "Request failed");
    result.textContent = `Estimated monthly rent: ₦${body.predicted_monthly_rent_ngn.toLocaleString("en-NG")} · Model ${body.model_version}. ${body.disclaimer}`;
  } catch (error) {
    result.textContent = `Error: ${error.message}. Check that the API is running.`;
  }
});
