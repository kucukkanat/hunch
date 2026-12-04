//! `#[derive(Task)]` and `#[derive(Choice)]` for typed Hunch tasks in Rust.
//!
//! ```ignore
//! #[derive(hunch_core::Choice)]
//! enum Team {
//!     #[criteria("Charges, refunds and invoices")] Payments,
//!     #[criteria("Parcels and delivery")] Shipping,
//! }
//!
//! #[derive(hunch_core::Task)]
//! struct Triage {
//!     #[noul("Is this urgent?", yes = "Customer is blocked", no = "Can wait")] urgent: Noul,
//!     #[choice("Which team owns it?")] team: Choice<Team>,
//!     #[score("How severe?", levels("cosmetic", "degraded", "blocked"))] severity: Score,
//!     #[spans("Extract entities", person = "A person's name")] entities: Spans,
//! }
//!
//! let t: Triage = model.ask(&state)?;
//! ```

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TS2;
use quote::quote;
use syn::punctuated::Punctuated;
use syn::{parse_macro_input, Data, DeriveInput, Expr, ExprLit, Fields, Lit, Meta, Token};

fn lit_str(e: &Expr) -> Option<String> {
    if let Expr::Lit(ExprLit {
        lit: Lit::Str(s), ..
    }) = e
    {
        Some(s.value())
    } else {
        None
    }
}

fn snake(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// Derive `ChoiceEnum` for a fieldless enum. Variant names become snake_case option names
/// (override with `#[name = "..."]`); `#[criteria("...")]` describes each option.
#[proc_macro_derive(Choice, attributes(criteria, name))]
pub fn derive_choice(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let ident = &input.ident;
    let Data::Enum(e) = &input.data else {
        return syn::Error::new_spanned(ident, "Choice can only be derived for enums")
            .to_compile_error()
            .into();
    };
    let mut opts = Vec::new();
    let mut from = Vec::new();
    let mut to = Vec::new();
    for v in &e.variants {
        if !matches!(v.fields, Fields::Unit) {
            return syn::Error::new_spanned(v, "Choice variants cannot have fields")
                .to_compile_error()
                .into();
        }
        let vi = &v.ident;
        let mut name = snake(&vi.to_string());
        let mut crit = String::new();
        for a in &v.attrs {
            if a.path().is_ident("criteria") {
                if let Ok(s) = a.parse_args::<syn::LitStr>() {
                    crit = s.value();
                }
            } else if a.path().is_ident("name") {
                if let Meta::NameValue(nv) = &a.meta {
                    if let Some(s) = lit_str(&nv.value) {
                        name = s;
                    }
                }
            }
        }
        opts.push(quote! { (#name, #crit) });
        from.push(quote! { #name => Some(Self::#vi), });
        to.push(quote! { Self::#vi => #name, });
    }
    quote! {
        impl ::hunch_core::typed::ChoiceEnum for #ident {
            fn options() -> Vec<(&'static str, &'static str)> { vec![#(#opts),*] }
            fn from_name(name: &str) -> Option<Self> { match name { #(#from)* _ => None } }
            fn name(&self) -> &'static str { match self { #(#to)* } }
        }
    }
    .into()
}

fn question_for(field: &syn::Field) -> syn::Result<Option<TS2>> {
    for a in &field.attrs {
        let kind = ["noul", "choice", "score", "spans"]
            .into_iter()
            .find(|k| a.path().is_ident(k));
        let Some(kind) = kind else { continue };
        let args: Punctuated<Expr, Token![,]> = a.parse_args_with(Punctuated::parse_terminated)?;
        let mut it = args.iter();
        let instructions = it.next().and_then(lit_str).ok_or_else(|| {
            syn::Error::new_spanned(a, "first argument must be the instructions string")
        })?;
        let mut pairs: Vec<(String, String)> = Vec::new();
        let mut levels: Vec<String> = Vec::new();
        let mut threshold: Option<f64> = None;
        for e in it {
            match e {
                Expr::Assign(asg) => {
                    let key = quote!(#asg.left).to_string();
                    let key = match &*asg.left {
                        Expr::Path(p) => p.path.get_ident().map(|i| i.to_string()).unwrap_or(key),
                        _ => key,
                    };
                    if key == "threshold" {
                        if let Expr::Lit(ExprLit {
                            lit: Lit::Float(f), ..
                        }) = &*asg.right
                        {
                            threshold = Some(f.base10_parse()?);
                        }
                        continue;
                    }
                    let val = lit_str(&asg.right)
                        .ok_or_else(|| syn::Error::new_spanned(&asg.right, "expected a string"))?;
                    pairs.push((key, val));
                }
                Expr::Call(c) if quote!(#c.func).to_string().contains("levels") => {
                    for arg in &c.args {
                        levels.push(lit_str(arg).ok_or_else(|| {
                            syn::Error::new_spanned(arg, "levels must be strings")
                        })?);
                    }
                }
                other => return Err(syn::Error::new_spanned(other, "unexpected argument")),
            }
        }
        let ty = &field.ty;
        let q = match kind {
            "noul" => {
                let t = pairs
                    .iter()
                    .find(|p| p.0 == "yes")
                    .map(|p| p.1.clone())
                    .unwrap_or_default();
                let f = pairs
                    .iter()
                    .find(|p| p.0 == "no")
                    .map(|p| p.1.clone())
                    .unwrap_or_default();
                quote! { ::hunch_core::serde_json::json!({"type": "noul", "instructions": #instructions, "criteria": {"true": #t, "false": #f}}) }
            }
            "choice" => quote! {{
                let mut c = ::hunch_core::serde_json::Map::new();
                for (n, d) in <#ty as ::hunch_core::typed::FromAnswer>::options() { c.insert(n.to_string(), ::hunch_core::serde_json::json!(d)); }
                ::hunch_core::serde_json::json!({"type": "choice", "instructions": #instructions, "criteria": c})
            }},
            "score" => {
                quote! { ::hunch_core::serde_json::json!({"type": "score", "instructions": #instructions, "criteria": [#(#levels),*]}) }
            }
            _ => {
                let keys = pairs.iter().map(|p| &p.0);
                let vals = pairs.iter().map(|p| &p.1);
                let th = threshold.unwrap_or(0.5);
                quote! { ::hunch_core::serde_json::json!({"type": "spans", "instructions": #instructions, "threshold": #th, "criteria": {#(#keys: #vals),*}}) }
            }
        };
        return Ok(Some(q));
    }
    Ok(None)
}

/// Derive `TypedTask` for a struct whose fields are answers (`Noul`, `Choice<E>`, `Score`, `Spans`).
#[proc_macro_derive(Task, attributes(noul, choice, score, spans))]
pub fn derive_task(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let ident = &input.ident;
    let Data::Struct(s) = &input.data else {
        return syn::Error::new_spanned(ident, "Task can only be derived for structs")
            .to_compile_error()
            .into();
    };
    let Fields::Named(fields) = &s.fields else {
        return syn::Error::new_spanned(ident, "Task needs named fields")
            .to_compile_error()
            .into();
    };
    let mut inserts = Vec::new();
    let mut builds = Vec::new();
    for f in &fields.named {
        let fi = f.ident.as_ref().unwrap();
        let name = fi.to_string();
        let ty = &f.ty;
        match question_for(f) {
            Ok(Some(q)) => {
                inserts.push(quote! { m.insert(#name.to_string(), #q); });
                builds.push(quote! {
                    #fi: <#ty as ::hunch_core::typed::FromAnswer>::from_answer(
                        answers.get(#name).ok_or_else(|| ::hunch_core::HunchError::invalid(concat!("missing answer `", #name, "`")))?
                    )?,
                });
            }
            Ok(None) => {
                return syn::Error::new_spanned(
                    f,
                    "annotate with #[noul], #[choice], #[score] or #[spans]",
                )
                .to_compile_error()
                .into()
            }
            Err(e) => return e.to_compile_error().into(),
        }
    }
    let task_name = snake(&ident.to_string());
    quote! {
        impl ::hunch_core::typed::TypedTask for #ident {
            fn name() -> &'static str { #task_name }
            fn questions() -> ::hunch_core::serde_json::Map<String, ::hunch_core::serde_json::Value> {
                let mut m = ::hunch_core::serde_json::Map::new();
                #(#inserts)*
                m
            }
            fn from_answers(answers: &::hunch_core::serde_json::Map<String, ::hunch_core::serde_json::Value>) -> ::hunch_core::Result<Self> {
                Ok(Self { #(#builds)* })
            }
        }
    }
    .into()
}
