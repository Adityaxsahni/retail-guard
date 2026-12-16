# Backend (Steps 6 and 8)

* `cart/`: **Step 6**, the virtual cart per temporary customer ID, stored in
  PostgreSQL (or SQLite), compared with the bill at the counter, with silent
  alerts for staff. See `cart/README.md`. Quick try: `python -m backend.cart.demo`.
* `app/`: **Step 8**, FastAPI on the same tables: alert list and detail,
  evidence clips the browser can play, Approve / Dismiss (`cart.db.decide`,
  final once made), plain-language search (Step 7), and live alerts over
  Server-Sent Events. It also serves the React dashboard from `frontend/dist/`.
  See `app/README.md`. Quick try: `python -m backend.app.demo && python -m backend.app.serve --open`.
