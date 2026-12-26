import streamlit as st
import pandas as pd
from modules.report_logic import (
    get_profit,
    load_report,
    load_single_item_report,
    load_specific_report,
    model_single_item_report,
    time_series_cache,
)
from modules import trade_journal
import config


st.set_page_config(layout="wide")
def start_server():
    st.title("OSRS GE Report Dashboard")
    
    #-----------GENERAL REPORT OPTIONS----------------
    # General report options
    st.sidebar.header("General Report Options")
    report_type = st.sidebar.selectbox(
        "Select Report Type",
        options=["5-minute", "Hourly", "Daily"]
    )
    profit_weight = st.sidebar.number_input("Profit Weight", 
                                            value=config.general_profit_weight,
                                            max_value=1.0,
                                            min_value=0.0,
                                            step=0.01)
    sold_weight = st.sidebar.number_input("Percent_Sold Weight",
                                          value=config.general_sold_weight, 
                                            max_value=1.0,
                                            min_value=0.0,
                                            step=0.01)
    roi_weight = st.sidebar.number_input("ROI Weight", 
                                            value=config.general_roi_weight,
                                            max_value=1.0,
                                            min_value=0.0,
                                            step=0.01)
    vol_weight = st.sidebar.number_input("Volume Weight", 
                                            value=config.general_vol_weight,
                                            max_value=1.0,
                                            min_value=0.0,
                                            step=0.01)
    report_weights = [profit_weight,sold_weight,roi_weight,vol_weight]
    # Load report in advance so it's available in both tabs if needed
    report_df = pd.DataFrame()
    if st.sidebar.button("Generate General Report"):
        with st.spinner("Generating report..."):
            report_df = load_report(report_type=report_type,
                                    weights=report_weights)

    st.sidebar.markdown("---")

    #-----------SHOCK REPORT OPTIONS----------------
    st.sidebar.header("Specific Report Options")
    # Shock Report Options
    specific_report_type = st.sidebar.selectbox(
        "Select Report Type",
        options=["Shock-Report", "High-alch Report"]
    )
    specific_report_df = pd.DataFrame()

    if st.sidebar.button("Generate Specific Report"):
        with st.spinner("Generating report..."):
            specific_report_df = load_specific_report(report_type=specific_report_type)

    #-----------Single Item REPORT OPTIONS----------------
    st.sidebar.header("Single-Item Report Options")
    # Shock Report Options
    item_report_name = st.sidebar.text_input("Item Name") # Get name of item to run report on
    item_report_type = st.sidebar.selectbox(
        "Select Report Type",
        options=["5m", '1h', '24h']
    )
    item_report_df = pd.DataFrame()

    if st.sidebar.button("Generate Single-Item Report"):
        with st.spinner("Generating report..."):
            item_report_df = load_single_item_report(item_name=item_report_name,
                                                     report_type=item_report_type)
            with st.spinner("Modeling using selected time-series..."):
                # Model time-series for item then return a prediction df and a figure to plot
                single_item_pred_df, single_item_fig= model_single_item_report(item_report_df=item_report_df, item_report_type=item_report_type)



    #-----------OTHER OPTIONS----------------
    st.sidebar.markdown("---")

    # Initialize the timestamp in session state if it doesn't exist
    if "last_update" not in st.session_state:
        st.session_state.last_update = "Never"

    # Display the last run time above the button
    st.sidebar.write(f"Last updated: {st.session_state.last_update}")
    if st.sidebar.button("Update Data Cache"):
        with st.spinner("Caching time-series data..."):
            time_series_cache()
            # Update the timestamp after the function finishes
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.last_update = now
            
            # Rerun to refresh the "Last updated" text immediately
            st.rerun()

    st.sidebar.markdown("----")
    st.sidebar.header("Profit Calc")
    buy_value = st.sidebar.text_input(label="Buy Value", value = "0")
    sell_value = st.sidebar.text_input(label="Sell Value", value = "0")
    vol = st.sidebar.text_input(label="Volume", value="1")
    if st.sidebar.button("Get Profit"):
        # Check if k is used
        if "k" in buy_value:
            buy_value = buy_value.replace('k', '')
        
        if "k" in sell_value:
            sell_value = sell_value.replace('k', '')

        buy_value = float(buy_value)
        sell_value = float(sell_value)
        vol = int(vol)
        margin, profit = get_profit(buy_value=buy_value, sell_value=sell_value, vol=vol)

        # Format display values in terms of k if they are above 1k

        if margin >= 1000:
            margin = f"{round(margin/1000,0)}k"
        if profit >= 1000:
            profit = f"{round(profit/1000,0)}k"

        st.sidebar.text_input(label="Margin Value", value=str(margin))
        st.sidebar.text_input(label="Profit Value", value=str(profit))
    
    #-----------TABS----------------
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 General Report", "📊 Specific Report", "📈 Single-Item Report", "🧾 Trade Journal"]
    )
    
    with tab1:
        if not report_df.empty:
            st.subheader(f"Results for {report_type}")
            # Create a row with 5 columns: 1 for the subheader, 4 for the number inputs

            st.dataframe(report_df.reset_index(drop=True), hide_index=True)
        else:
            st.info("Select a report type and click Generate Report.")

    with tab2:
        if not specific_report_df.empty:
            st.subheader(f"Results for {specific_report_type}")
            if specific_report_type == "Shock-Report":
                st.caption(
                    "Good results use the 24-hour average low as the after-tax exit target, "
                    "require hourly average low to exceed the latest low by 2%, and estimate "
                    f"at least {config.SHOCK_MIN_ESTIMATED_PROFIT_GP:,} GP profit. "
                    "Potential profit is shown in thousands of GP."
                )
            report_note = specific_report_df.attrs.get("note")
            if report_note:
                st.caption(report_note)
            st.dataframe(specific_report_df.reset_index(drop=True), hide_index=True)
        else:
            st.info(
                specific_report_df.attrs.get(
                    "message",
                    "Select a report type and click Generate Report.",
                )
            )
    with tab3:
        st.subheader("Single Item Report")
        if not item_report_df.empty:
            st.subheader(f"Results for {item_report_name} at time step {item_report_type}")
            if single_item_fig:
                st.pyplot(single_item_fig)
                st.subheader("Prediticion Table")
                st.dataframe(single_item_pred_df.reset_index(drop=True), hide_index=True)
            st.subheader("Historical table")
            st.dataframe(item_report_df.reset_index(drop=True), hide_index=True)

    with tab4:
        st.subheader("Trade Journal")
        item_mapping_df = pd.read_csv(f"{config.DATA_DIR}item_mapping.csv")
        journal_items = item_mapping_df[["id", "name"]].dropna().drop_duplicates("id")
        item_options = [
            (int(row.id), str(row.name))
            for row in journal_items.itertuples(index=False)
        ]
        positions, sales = trade_journal.load_journal()

        form_col1, form_col2 = st.columns(2)
        with form_col1:
            st.markdown("#### Log a buy")
            with st.form("trade_journal_buy"):
                selected_item = st.selectbox(
                    "Item",
                    options=item_options,
                    format_func=lambda item: f"{item[1]} (ID {item[0]})",
                )
                buy_quantity = st.number_input(
                    "Quantity bought",
                    min_value=1,
                    value=1,
                    step=1,
                )
                buy_unit_price = st.number_input(
                    "Buy price per item (GP)",
                    min_value=1,
                    value=1,
                    step=1,
                )
                buy_submitted = st.form_submit_button("Log buy")
                if buy_submitted:
                    try:
                        trade_journal.add_purchase(
                            item_id=selected_item[0],
                            item_name=selected_item[1],
                            quantity=buy_quantity,
                            unit_price=buy_unit_price,
                        )
                    except ValueError as error:
                        st.error(str(error))
                    else:
                        st.success("Buy logged.")

        open_positions = positions.loc[positions["remaining_quantity"] > 0]
        with form_col2:
            st.markdown("#### Log a sale")
            if open_positions.empty:
                st.info("Log a buy to create an open position.")
            else:
                position_labels = {
                    int(row.position_id): (
                        f"{row.item_name} — {int(row.remaining_quantity)} remaining "
                        f"at {int(row.buy_unit_price):,} GP/item "
                        f"(bought {row.bought_at})"
                    )
                    for row in open_positions.itertuples(index=False)
                }
                with st.form("trade_journal_sale"):
                    position_id = st.selectbox(
                        "Open buy position",
                        options=list(position_labels),
                        format_func=lambda selected_id: position_labels[selected_id],
                    )
                    selected_position = open_positions.loc[
                        open_positions["position_id"] == position_id
                    ].iloc[0]
                    sale_quantity = st.number_input(
                        "Quantity sold",
                        min_value=1,
                        max_value=int(selected_position["remaining_quantity"]),
                        value=int(selected_position["remaining_quantity"]),
                        step=1,
                        key=f"trade_journal_sale_quantity_{position_id}",
                    )
                    sale_unit_price = st.number_input(
                        "Sell price per item (GP)",
                        min_value=1,
                        value=1,
                        step=1,
                        key=f"trade_journal_sale_price_{position_id}",
                    )
                    sale_submitted = st.form_submit_button("Log sale")
                    if sale_submitted:
                        try:
                            trade_journal.add_sale_fill(
                                position_id=position_id,
                                quantity=sale_quantity,
                                unit_price=sale_unit_price,
                            )
                        except ValueError as error:
                            st.error(str(error))
                        else:
                            st.success("Sale logged.")

        positions, sales = trade_journal.load_journal()
        open_positions = positions.loc[positions["remaining_quantity"] > 0]
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Open positions", len(open_positions))
        metric2.metric(
            "Items remaining",
            f"{int(open_positions['remaining_quantity'].sum()):,}",
        )
        metric3.metric(
            "Realized profit",
            f"{positions['realized_profit_gp'].sum():,.0f} GP",
        )

        st.markdown("#### Position history")
        position_columns = [
            "item_name",
            "bought_at",
            "bought_quantity",
            "buy_unit_price",
            "sold_quantity",
            "remaining_quantity",
            "avg_sell_unit_price",
            "tax_paid_gp",
            "realized_profit_gp",
            "status",
        ]
        st.dataframe(positions[position_columns], hide_index=True)

        st.markdown("#### Sale fills")
        sale_columns = [
            "item_name",
            "sold_at",
            "quantity",
            "sell_unit_price",
            "tax_paid_gp",
            "realized_profit_gp",
        ]
        st.dataframe(sales[sale_columns], hide_index=True)
if __name__ == "__main__":
    start_server()
