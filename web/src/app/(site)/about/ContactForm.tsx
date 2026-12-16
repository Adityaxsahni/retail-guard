"use client";

import { type FormEvent, useState } from "react";

import { Button, Input, Label, Select, Textarea } from "@/components/ui";
import { CONTACT_EMAIL } from "@/lib/site";

export function ContactForm() {
  const [errors, setErrors] = useState<Record<string, string>>({});

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    const name = String(data.get("name") ?? "").trim();
    const subject = String(data.get("subject") ?? "Demo");
    const body = String(data.get("body") ?? "").trim();
    const next: Record<string, string> = {};
    if (name.length < 2) next.name = "Please write your name.";
    if (body.length < 10) next.body = "A sentence or two, please (10 letters or more).";
    setErrors(next);
    if (Object.keys(next).length) return;
    window.location.href = `mailto:${CONTACT_EMAIL}?subject=${encodeURIComponent(`Retail Guard: ${subject}`)}&body=${encodeURIComponent(`${body}\n\n${name}`)}`;
  }

  return (
    <form onSubmit={submit} noValidate className="space-y-4 rounded-2xl border border-border bg-surface p-5">
      <div>
        <Label htmlFor="name">Your name</Label>
        <Input id="name" name="name" autoComplete="name" aria-invalid={!!errors.name} aria-describedby={errors.name ? "name-err" : undefined} />
        {errors.name && (
          <p id="name-err" className="mt-1 text-xs text-danger">
            {errors.name}
          </p>
        )}
      </div>
      <div>
        <Label htmlFor="subject">About</Label>
        <Select id="subject" name="subject" defaultValue="Demo">
          <option>Demo</option>
          <option>Shop trial</option>
          <option>Project question</option>
        </Select>
      </div>
      <div>
        <Label htmlFor="body">Message</Label>
        <Textarea id="body" name="body" aria-invalid={!!errors.body} aria-describedby={errors.body ? "body-err" : undefined} />
        {errors.body && (
          <p id="body-err" className="mt-1 text-xs text-danger">
            {errors.body}
          </p>
        )}
      </div>
      <Button type="submit">Write email</Button>
    </form>
  );
}
