import type { Metadata } from "next";

import "./globals.css";


export const metadata: Metadata = {
  title: "RAG Debugging Platform",
  description: "AI observability workspace for retrieval debugging and answer attribution.",
};


export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

