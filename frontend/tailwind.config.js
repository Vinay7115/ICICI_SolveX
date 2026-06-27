/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        // ICICI Prudential brand — orange + burgundy/maroon
        brand: {
          DEFAULT: "hsl(var(--brand))",          // ICICI orange
          foreground: "hsl(var(--brand-foreground))",
          50: "hsl(28 100% 96%)",
          100: "hsl(28 100% 92%)",
          400: "hsl(28 92% 60%)",
          500: "hsl(24 92% 52%)",
          600: "hsl(20 90% 46%)",
        },
        maroon: {
          DEFAULT: "hsl(var(--maroon))",         // Prudential burgundy
          foreground: "hsl(var(--maroon-foreground))",
          700: "hsl(340 65% 30%)",
          800: "hsl(340 68% 24%)",
          900: "hsl(340 70% 18%)",
        },
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        success: {
          DEFAULT: "hsl(var(--success))",
          foreground: "hsl(var(--success-foreground))",
        },
        warning: {
          DEFAULT: "hsl(var(--warning))",
          foreground: "hsl(var(--warning-foreground))",
        },
        info: {
          DEFAULT: "hsl(var(--info))",
          foreground: "hsl(var(--info-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        popover: {
          DEFAULT: "hsl(var(--popover))",
          foreground: "hsl(var(--popover-foreground))",
        },
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ["'Plus Jakarta Sans'", "Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      borderRadius: {
        lg: "var(--radius)",
        md: "calc(var(--radius) - 2px)",
        sm: "calc(var(--radius) - 4px)",
        "2xl": "calc(var(--radius) + 6px)",
      },
      boxShadow: {
        brand: "0 10px 30px -10px hsl(var(--brand) / 0.45)",
        glow: "0 0 0 1px hsl(var(--brand) / 0.15), 0 8px 30px -8px hsl(var(--brand) / 0.30)",
        card: "0 1px 2px hsl(220 40% 2% / 0.04), 0 8px 24px -12px hsl(220 40% 2% / 0.12)",
      },
      backgroundImage: {
        "brand-gradient": "linear-gradient(135deg, hsl(var(--brand)) 0%, hsl(var(--maroon)) 100%)",
        "brand-sheen": "linear-gradient(135deg, hsl(24 92% 52%) 0%, hsl(8 80% 48%) 45%, hsl(340 68% 30%) 100%)",
      },
      keyframes: {
        "fade-in": { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "translateY(0)" } },
        "scale-in": { from: { opacity: "0", transform: "scale(0.96)" }, to: { opacity: "1", transform: "scale(1)" } },
        shimmer: { "100%": { transform: "translateX(100%)" } },
        "pulse-ring": { "0%": { boxShadow: "0 0 0 0 hsl(var(--brand) / 0.5)" }, "70%": { boxShadow: "0 0 0 10px hsl(var(--brand) / 0)" }, "100%": { boxShadow: "0 0 0 0 hsl(var(--brand) / 0)" } },
        float: { "0%,100%": { transform: "translateY(0)" }, "50%": { transform: "translateY(-6px)" } },
      },
      animation: {
        "fade-in": "fade-in 0.5s ease-out both",
        "scale-in": "scale-in 0.35s ease-out both",
        shimmer: "shimmer 1.8s infinite",
        "pulse-ring": "pulse-ring 1.8s cubic-bezier(0.4,0,0.6,1) infinite",
        float: "float 4s ease-in-out infinite",
      },
    },
  },
  plugins: [],
}
