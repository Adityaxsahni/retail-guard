"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

export default function StaffHome() {
  const router = useRouter();
  useEffect(() => router.replace("/app/live/"), [router]);
  return null;
}
