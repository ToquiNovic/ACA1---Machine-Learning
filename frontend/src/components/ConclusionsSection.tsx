import { BookCheck, CheckCircle2, Scale, ShieldCheck, Sparkles } from "lucide-react";

const INSIGHTS = [
  {
    icon: Scale,
    accent: "text-emerald-700 dark:text-emerald-300",
    title: "1. La paradoja de la Accuracy en clases desbalanceadas",
    body: "Con un 88.73% de casos negativos, el modelo sin pesos logra 90.08% de exactitud pero apenas 21.12% de Recall (deja escapar 549 suscriptores reales). Aplicar class_weight y calibrar el umbral eleva el Recall a 54.74%–55.03% y el F1-Score a 0.4971–0.5096.",
  },
  {
    icon: Sparkles,
    accent: "text-sky-700 dark:text-sky-300",
    title: "2. Por qué suben MAE y RMSE al balancear",
    body: "Al dar mayor peso a la clase minoritaria, el modelo desplaza las probabilidades hacia arriba para penalizar falsos negativos. Eso altera la calibración absoluta (MAE sube de 0.1563 a 0.3545) mientras mejora el ordenamiento (ROC-AUC) y exige subir el umbral de decisión a 0.66–0.72.",
  },
  {
    icon: ShieldCheck,
    accent: "text-amber-700 dark:text-amber-300",
    title: "3. Control riguroso contra Data Leakage",
    body: "Eliminar 12 duplicados antes del split estratificado, ajustar imputadores y StandardScaler solo en entrenamiento y excluir duration evita un ROC-AUC engañoso de 0.9341, garantizando validez real antes de realizar la llamada.",
  },
  {
    icon: CheckCircle2,
    accent: "text-violet-700 dark:text-violet-300",
    title: "4. Regresión Logística vs. MLP en TensorFlow",
    body: "La Regresión Logística en TensorFlow iguala el desempeño de Scikit-Learn (F1 0.4971 vs. 0.4997) con alta interpretabilidad de pesos macroeconómicos. El MLP aporta una mejora adicional (F1 0.5096, PR-AUC 0.4718) al capturar relaciones no lineales.",
  },
];

export function ConclusionsSection() {
  return (
    <section
      id="sec-conclusiones"
      className="mx-auto flex max-w-6xl scroll-mt-16 flex-col gap-6 border-t border-slate-200 px-4 py-10 sm:px-6 dark:border-slate-800/70"
    >
      <div className="flex flex-col gap-2">
        <span className="text-xs font-bold uppercase tracking-widest text-violet-600 dark:text-violet-400">
          Sección 3 · Análisis Crítico y Conclusiones (20%)
        </span>
        <h2 className="flex items-center gap-2 text-2xl font-bold text-slate-900 dark:text-white">
          <BookCheck className="h-6 w-6 text-violet-500 dark:text-violet-400" />
          Hallazgos Técnicos y Decisiones de Ingeniería
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Síntesis reflexiva de los compromisos (<em>trade-offs</em>) encontrados durante el modelado
          supervisado y recomendaciones para producción.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {INSIGHTS.map((item) => {
          const Icon = item.icon;
          return (
            <article key={item.title} className="glass-card flex flex-col gap-2 rounded-2xl p-5">
              <h3 className={`flex items-center gap-2 text-base font-bold ${item.accent}`}>
                <Icon className="h-4 w-4 shrink-0" />
                {item.title}
              </h3>
              <p className="text-xs leading-relaxed text-slate-600 sm:text-sm dark:text-slate-300">
                {item.body}
              </p>
            </article>
          );
        })}
      </div>

      <div className="glass-card rounded-2xl border border-slate-200 bg-slate-50/90 p-5 text-xs leading-relaxed text-slate-600 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
        <p className="font-semibold text-slate-900 dark:text-slate-200">
          Referencias principales (APA 7.ª edición):
        </p>
        <ul className="mt-2 flex flex-col gap-1.5">
          <li>
            Moro, S., Cortez, P., &amp; Rita, P. (2014). A data-driven approach to predict the
            success of bank telemarketing. <em>Decision Support Systems</em>, 62, 22–31.
          </li>
          <li>
            Abadi, M., et al. (2016). TensorFlow: Large-scale machine learning on heterogeneous
            distributed systems. <em>arXiv:1603.04467</em>.
          </li>
          <li>
            Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.{" "}
            <em>Journal of Machine Learning Research</em>, 12, 2825–2830.
          </li>
        </ul>
      </div>
    </section>
  );
}
