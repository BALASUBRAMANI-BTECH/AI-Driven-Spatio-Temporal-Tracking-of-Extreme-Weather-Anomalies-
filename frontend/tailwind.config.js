/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#060b16",
          900: "#0b1324",
          800: "#111d35",
          700: "#1a2b4b",
        },
      },
    },
  },
  plugins: [],
};
