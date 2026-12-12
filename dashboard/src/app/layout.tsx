import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "OCC AI Video Editor — Studio Review Dashboard",
  description: "One Creed Collective autonomous video editing harness, modular stage versioning & OCC Brain review UI.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-zinc-950 text-zinc-100 antialiased">{children}</body>
    </html>
  );
}
