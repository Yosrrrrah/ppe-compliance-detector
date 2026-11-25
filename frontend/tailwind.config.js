/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#07111f",
        panel: "#0d1a2a",
        line: "#1d2c3e",
        mint: "#54e2b2",
      },
      boxShadow: {
        glow: "0 0 32px rgb(84 226 178 / 12%)",
      },
    },
  },
  plugins: [],
};
