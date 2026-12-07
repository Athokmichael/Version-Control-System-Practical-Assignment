"""Full-data descriptive analysis and generated findings (no personal names exported)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rfm_segments(raw):
    data = raw.copy()
    data['date'] = pd.to_datetime(data['order date (DateOrders)'])
    reference = data.date.max().normalize() + pd.Timedelta(days=1)
    # Order Item Total already contains quantity and discounts. Do not multiply again.
    rfm = data.groupby('Order Customer Id').agg(last_order=('date','max'),
        frequency=('Order Id','nunique'), monetary=('Order Item Total','sum'))
    rfm['recency'] = (reference-rfm.pop('last_order')).dt.days
    for column in ['recency','frequency','monetary']:
        q = rfm[column].quantile([.25,.5,.75]).to_numpy()
        # Equal values receive equal scores, even where quartiles coincide.
        score = np.searchsorted(q,rfm[column].to_numpy(),side='left') + 1
        rfm[column+'_score'] = 5-score if column=='recency' else score
    rfm['total_score'] = rfm[['recency_score','frequency_score','monetary_score']].sum(axis=1)
    rfm['segment'] = np.select([rfm.total_score>=10,rfm.total_score>=8,rfm.total_score>=6],
        ['Champions','Loyal / promising','Needs attention'],default='At risk')
    return rfm


def analyse(raw, output):
    output = Path(output)
    eda = output/'analysis'
    eda.mkdir(parents=True,exist_ok=True)
    fraud = raw['Order Status'].eq('SUSPECTED_FRAUD')
    late = raw['Delivery Status'].eq('Late delivery')
    dates = pd.to_datetime(raw['order date (DateOrders)'])
    tables = {
        'missing_values':raw.isna().sum().rename('missing_rows').to_frame(),
        'sales_by_market':raw.groupby('Market')['Sales per customer'].sum().sort_values(ascending=False).to_frame('sales'),
        'sales_by_region':raw.groupby('Order Region')['Sales per customer'].sum().sort_values(ascending=False).to_frame('sales'),
        'category_sales':raw.groupby('Category Name').agg(sales=('Sales','sum'),average_sales=('Sales','mean'),average_price=('Product Price','mean')),
        'quarterly_sales':raw.groupby(dates.dt.to_period('Q'))['Sales'].sum().to_frame('sales'),
        'payment_by_region':pd.crosstab(raw['Order Region'],raw['Type']),
        'fraud_by_region':raw.loc[fraud,'Order Region'].value_counts().to_frame('suspected_fraud_rows'),
        'fraud_by_category':raw.loc[fraud,'Category Name'].value_counts().to_frame('suspected_fraud_rows'),
        'loss_by_category':raw.loc[raw['Benefit per order']<0].groupby('Category Name')['Benefit per order'].agg(['size','sum']),
        'loss_by_region':raw.loc[raw['Benefit per order']<0].groupby('Order Region')['Benefit per order'].agg(['size','sum']),
        'late_by_category':raw.loc[late,'Category Name'].value_counts().to_frame('late_rows'),
        'delivery_by_region':pd.DataFrame({'region':raw['Order Region'],'late':late,'risk':raw['Late_delivery_risk']}).groupby('region').agg(['sum','mean']),
        'shipping_performance':pd.DataFrame({'mode':raw['Shipping Mode'],'late':late}).groupby('mode').agg(rows=('late','size'),late_rows=('late','sum'),late_rate=('late','mean')),
        'late_shipping_by_region':pd.crosstab(raw.loc[late,'Order Region'],raw.loc[late,'Shipping Mode']),
        'numeric_correlation':raw.select_dtypes(include='number').corr(),
    }
    for period, values in [('year',dates.dt.year),('month',dates.dt.month),('weekday',dates.dt.dayofweek),('hour',dates.dt.hour)]:
        tables['sales_by_'+period] = raw.groupby(values)['Sales'].agg(['size','sum','mean'])
    rfm = rfm_segments(raw)
    # Aggregate segments only; no customer IDs or names are published.
    tables['customer_segments'] = rfm.groupby('segment').agg(customers=('total_score','size'),
        mean_recency=('recency','mean'), mean_frequency=('frequency','mean'),total_monetary=('monetary','sum'))
    tables['rfm_score_distribution'] = rfm['total_score'].value_counts().sort_index().to_frame('customers')
    for name, table in tables.items():
        table.to_csv(eda/(name+'.csv'))
    fig, axes = plt.subplots(2,2,figsize=(14,10))
    tables['sales_by_market'].plot.bar(ax=axes[0,0],legend=False,title='Recorded sales by market')
    tables['quarterly_sales'].plot(ax=axes[0,1],legend=False,title='Quarterly recorded sales')
    tables['shipping_performance']['late_rate'].mul(100).plot.bar(ax=axes[1,0],title='Late delivery rate by shipping mode')
    axes[1,0].set_ylabel('Percent of rows')
    tables['customer_segments']['customers'].plot.bar(ax=axes[1,1],title='RFM customer segments')
    fig.tight_layout();fig.savefig(output/'analysis.png',dpi=140);plt.close(fig)
    summary = {'records':len(raw),'unique_orders':int(raw['Order Id'].nunique()),'columns':len(raw.columns),
        'fraud_orders':int(fraud.sum()),'fraud_rate':float(fraud.mean()),
        'late_deliveries':int(late.sum()),'late_rate':float(late.mean()),
        'revenue_lost':float(raw.loc[raw['Benefit per order']<0,'Benefit per order'].sum()),
        'sales_by_market':tables['sales_by_market']['sales'].to_dict(),
        'fraud_by_payment':raw.loc[fraud,'Type'].value_counts().to_dict(),
        'customer_count':len(rfm),'customer_segments':tables['customer_segments']['customers'].to_dict()}
    return summary


def markdown_table(frame):
    def fmt(value):
        return f'{value:.4f}' if isinstance(value,(float,np.floating)) else str(value)
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+ '\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in frame.itertuples(index=False,name=None))


def write_report(summary, classification, regression, cv, output):
    output = Path(output)
    lines = ['# Measured findings', '',
        f"Full dataset: {summary['records']:,} order-item rows, {summary['unique_orders']:,} unique orders and {summary['columns']} columns. Models use {summary['model_rows']:,} sampled rows (seed 42). Counts below use the full file.", '',
        f"Suspected fraud: {summary['fraud_orders']:,} rows ({summary['fraud_rate']:.2%}); late delivery: {summary['late_deliveries']:,} rows ({summary['late_rate']:.2%}). Negative benefit totals {summary['revenue_lost']:,.2f}; this is recorded negative profit, not a causal estimate of lost revenue.", '',
        f"RFM analysis covers {summary['customer_count']:,} customer IDs. Frequency counts distinct orders; monetary value sums Order Item Total once per line. Recency is measured from the day after the dataset's latest date. Larger RFM scores indicate stronger engagement. Segment names are descriptive rules, not learned or validated customer classes.", '',
        '![Full-data analysis](analysis.png)', '',
        'The final quarter is incomplete: the dataset stops in January 2018. Its lower total does not establish a full-quarter sales decline. Shipping-mode rates are descriptive and do not establish that changing shipping mode causes a change in lateness.', '',
        '## Evaluation protocol', '',
        'All four tasks share an 80/20 order-group split. No Order Id occurs in both training and test sets. Cross-validation uses training rows only, with order groups separated and preprocessing fitted again within each fold. Models are selected by training CV F1 for classifiers and CV RMSE for regressors; the holdout is reserved for reporting. Classification metrics are percentages; AP is a fraction, and regression errors use original target units.', '',
        'Only the explicit pre-shipment inputs in summary.json are used. Actual shipping days, statuses, risk labels, identifiers, names, profits and monetary totals derived from the regression targets are excluded. Both regression tasks exclude quantity and sales as predictors. Categorical inputs use training-fitted ordinal encoding; this imposes an ordering and is a limitation for linear/distance models. Several classifiers use balanced class weights to address rare fraud. Neural networks are feed-forward MLPs, matching the Dense architecture in the source notebook; they are not recurrent models.', '',
        'The split measures new orders drawn from the same recorded population. Customers and products may recur; this is not a future-period, new-customer, or operational deployment validation. Suspected-fraud labels are not proof of actual fraud.', '']
    for task in ['fraud','late','sales','quantity']:
        table = (classification if task in ('fraud','late') else regression)
        chosen = summary['selected_models'][task]
        subset = table[table.task==task].drop(columns='task')
        lines += ['## '+task.title(), '', f'Selected by training cross-validation: **{chosen}**.', '', markdown_table(subset), '']
        if task in ('fraud','late'):
            winner = subset[subset.model==chosen].iloc[0]
            nn = subset[subset.model=='Neural Network'].iloc[0]
            lines += [f"Holdout F1: selected model {winner.f1:.2f}%; neural network {nn.f1:.2f}%. Inspect recall, precision and false positives before drawing conclusions from accuracy.", '']
        else:
            winner = subset[subset.model==chosen].iloc[0]
            nn = subset[subset.model=='Neural Network'].iloc[0]
            lines += [f'Holdout RMSE: selected model {winner.rmse:.4f}; neural network {nn.rmse:.4f}. Lower error is better.', '']
    total = int(cv.convergence_warnings.sum())
    runtime = int(cv.runtime_warnings.sum())
    lines += ['## Limitations', '', f'{total} convergence warnings and {runtime} numerical runtime warnings were recorded across fits; see cross_validation.csv for counts and messages by model. Runtime warnings about matrix multiplication occurred in this macOS numerical environment; predictions and CV metrics were checked for finite values, but an independent environment rerun is advisable before relying on numerical precision. No hyperparameter search, future-period backtest, or production deployment is claimed. Baselines and CV dispersion accompany scores to make weak performance visible. Earlier checked-in scores used outcome-derived inputs and are not comparable to these stricter experiments.', '']
    (output/'findings.md').write_text('\n'.join(lines),encoding='utf-8')
    fig, axes = plt.subplots(2,2,figsize=(16,12))
    for ax,task in zip(axes.ravel(),['fraud','late','sales','quantity']):
        table = classification if task in ('fraud','late') else regression
        metric = 'f1' if task in ('fraud','late') else 'rmse'
        table[table.task==task].set_index('model')[metric].sort_values().plot.barh(ax=ax,title=task.title()+' holdout '+metric.upper())
    fig.tight_layout();fig.savefig(output/'model_comparison.png',dpi=140);plt.close(fig)
